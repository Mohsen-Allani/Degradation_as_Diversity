"""Inference cost per probe.

Four configurations, median and p90 per probe in milliseconds:

1. one branch           degradation -> detection -> embedding
2. three branches       the same, run sequentially
3. three views batched  detection per view, embedding batched across the three
                        views in one forward pass
4. fusion alone         combining three score rows into one decision

Configuration 3 is batched through the embedder only. ``embed_batch`` takes a
list, so the three views share one forward pass, whereas SCRFD is called through
InsightFace's ``FaceAnalysis.get(img)``, which accepts one image at a time; so
detection stays per view.

IO and image decoding are excluded: every timed image is decoded once up front
and held in RAM, and the timers start on the decoded array. Degradation is a CPU
operation on that array and is included, reported separately.

    python scripts/timing.py                      # both datasets
    python scripts/timing.py --dataset lffd
    python scripts/timing.py --probes 500 --warmup 50

Writes findings/12_timing.csv and findings/12_timing_stages.csv.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WARMUP = 50
N_PROBES = {"kinect": 468, "lffd": 500}


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Clock:
    """perf_counter around a GPU call, with an explicit synchronise."""

    def __init__(self):
        self.t = {}

    def __call__(self, key, fn, *a, **kw):
        _sync()
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        _sync()
        self.t[key] = self.t.get(key, 0.0) + (time.perf_counter() - t0)
        return out

    def take(self):
        t, self.t = self.t, {}
        return t


def env_report():
    import onnxruntime as ort
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"gpu": gpu,
            "torch": torch.__version__,
            "torch cuda": torch.version.cuda,
            "onnxruntime": ort.__version__,
            "ort providers": ",".join(ort.get_available_providers()),
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()}"}


def measure(dataset, n_probes=None, warmup=WARMUP):
    os.environ["MASFACE_DATASET"] = dataset
    import torch
    from masface import config, data, degradation, fusion, pipeline, runtime
    from masface.detection import Detector
    from masface.recognition import MagFaceEmbedder

    config.set_dataset(dataset)
    n_probes = n_probes or N_PROBES[dataset]
    split = data.load_split()
    probes = split[split.role == "probe"].reset_index(drop=True)
    take = probes.head(warmup + n_probes)
    branches = list(config.AGENTS)
    degraders = {b: degradation.agent_degrader(b) for b in branches}

    print(f"\n=== {dataset}: {warmup} warm-up + {n_probes} timed probes, "
          f"{len(branches)} branches")
    print("    decoding images into RAM (IO and decode excluded from all timings)")
    imgs, sids = [], []
    for _, r in take.iterrows():
        im = cv2.imread(r.path)
        assert im is not None, f"unreadable: {r.path}"
        imgs.append(im)
        sids.append(int(r.sample_id))
    print(f"    {len(imgs)} images in RAM, {sum(i.nbytes for i in imgs) / 1e6:.0f} MB, "
          f"{imgs[0].shape[1]}x{imgs[0].shape[0]}")

    detector, embedder = Detector(), MagFaceEmbedder()
    templates, _ = pipeline.load_templates()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        free0, total0 = torch.cuda.mem_get_info()

    clock = Clock()
    rows, stage_rows = [], []

    for i, (img, sid) in enumerate(zip(imgs, sids)):
        timed = i >= warmup
        per_branch, views = {}, []

        # --- configurations 1 and 2: each branch end to end, sequentially ---
        for b in branches:
            clock.take()
            deg = clock("degrade", degraders[b], img, sid)
            crop, meta = clock("detect", detector.detect_align, deg)
            if meta["detected"]:
                clock("embed", embedder.embed_batch, [crop])
            t = clock.take()
            per_branch[b] = t
            views.append(crop if meta["detected"] else None)

        # --- configuration 3: same detections, one batched embedding call ---
        clock.take()
        for b in branches:
            deg = clock("degrade", degraders[b], img, sid)
            clock("detect", detector.detect_align, deg)
        ok = [v for v in views if v is not None]
        if ok:
            clock("embed", embedder.embed_batch, ok)
        batched = clock.take()

        # --- configuration 4: the fusion step alone ---
        sims = [np.random.default_rng(sid + k).standard_normal((1, templates.shape[0]))
                for k in range(len(branches))]
        quals = [np.full(1, 0.5) for _ in branches]
        dets = [np.ones(1, bool) for _ in branches]
        clock.take()
        clock("fuse", fusion.STRATEGIES["z-norm equal"], sims, quals, dets)
        fuse_t = clock.take()

        if not timed:
            continue

        one = [sum(t.values()) for t in per_branch.values()]
        rows.append({
            "one branch (ms)": float(np.mean(one)) * 1e3,
            "three branches sequential (ms)": float(sum(one)) * 1e3,
            "three views, embedding batched (ms)": sum(batched.values()) * 1e3,
            "fusion alone (ms)": fuse_t.get("fuse", 0.0) * 1e3,
        })
        agg = {}
        for t in per_branch.values():
            for k, v in t.items():
                agg[k] = agg.get(k, 0.0) + v
        stage_rows.append({k: v * 1e3 for k, v in agg.items()})
        for b, t in per_branch.items():
            rows[-1][f"branch {b} (ms)"] = sum(t.values()) * 1e3

    # --- throughput, for contrast with the single-probe latencies above -------
    # The numbers above are per-probe latency: one probe at a time, embedded in a
    # batch of 1. The full pipeline embeds in batches of 64 and overlaps reading
    # and degradation with GPU work on worker threads, so its cost per probe is
    # several times lower. This row goes through that pipeline, so unlike the
    # latencies above it includes reading and decoding the image from disk.
    timed = probes.head(warmup + n_probes).tail(n_probes).reset_index(drop=True)
    thr = {}
    for b in branches[:1]:                      # one branch characterises the rate
        _sync()
        t0 = time.perf_counter()
        aligned, det, _ = pipeline.run_detection(detector, timed, degrade=degraders[b],
                                                 desc=f"throughput {b}")
        pipeline.embed_frame(embedder, aligned, det, desc="throughput embed")
        _sync()
        thr["batched pipeline, one branch (ms/probe)"] = (
            (time.perf_counter() - t0) / len(timed) * 1e3)

    peak = {}
    if torch.cuda.is_available():
        free1, _ = torch.cuda.mem_get_info()
        peak = {"torch peak allocated (MB)": torch.cuda.max_memory_allocated() / 1e6,
                "process GPU in use after run (MB)": (free0 - free1) / 1e6 + 0.0,
                "GPU total (MB)": total0 / 1e6,
                "ort gpu_mem_limit (MB)": config.ORT_GPU_MEM_LIMIT / 1e6}
    runtime.release(detector, embedder)

    df = pd.DataFrame(rows)
    stages = pd.DataFrame(stage_rows)

    def stat(s):
        # nan-aware: a probe no branch detected contributes no embedding time,
        # which is a missing sample, not a zero.
        return {"median (ms)": float(np.nanmedian(s)),
                "p90 (ms)": float(np.nanpercentile(s, 90)),
                "mean (ms)": float(np.nanmean(s))}

    timing = pd.DataFrame([{"dataset": dataset, "configuration": c, **stat(df[c])}
                           for c in df.columns])
    tot = stages.sum(axis=1)
    share = pd.DataFrame([{"dataset": dataset, "stage": c, **stat(stages[c]),
                           "share of three-branch time": float((stages[c] / tot).mean())}
                          for c in stages.columns])
    for k, v in {**thr, **peak}.items():
        share.loc[len(share)] = {"dataset": dataset, "stage": k, "median (ms)": v,
                                 "p90 (ms)": np.nan, "mean (ms)": np.nan,
                                 "share of three-branch time": np.nan}
    return timing, share, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kinect", "lffd"])
    ap.add_argument("--probes", type=int)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    args = ap.parse_args()

    datasets = [args.dataset] if args.dataset else ["kinect", "lffd"]
    T, S = [], []
    for ds in datasets:
        t, s, _ = measure(ds, args.probes, args.warmup)
        T.append(t); S.append(s)

    timing = pd.concat(T, ignore_index=True)
    stages = pd.concat(S, ignore_index=True)
    env = env_report()
    for k, v in env.items():
        timing[k] = v
    timing.to_csv(ROOT / "findings" / "12_timing.csv", index=False)
    stages.to_csv(ROOT / "findings" / "12_timing_stages.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n--- environment ---")
    print(json.dumps(env, indent=2))
    print("\n--- per-probe cost ---")
    cols = ["dataset", "configuration", "median (ms)", "p90 (ms)", "mean (ms)"]
    print(timing[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n--- stage breakdown (summed over the three branches) ---")
    print(stages.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nIO and image decoding are excluded: images are decoded into RAM before timing.")
    print("Configuration 3 batches embedding across the three views; detection stays")
    print("per view because SCRFD is called through FaceAnalysis.get(img), one image at a time.")
    print("\nwrote findings/12_timing.csv and findings/12_timing_stages.csv")


if __name__ == "__main__":
    main()
