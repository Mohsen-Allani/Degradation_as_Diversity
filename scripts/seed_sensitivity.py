"""Sensitivity of the result to the degradation jitter seeds.

The reported branches use seeds 1, 2, 3. Each degradation operator samples its
strength and, for occlusion, its band position from a per-probe RNG keyed by that
seed, so a different seed means different pixels at the same severity. This
script repeats the three-branch experiment at four further seed triplets, at the
same severities, and reports the spread.

    python scripts/seed_sensitivity.py --dataset kinect
    python scripts/seed_sensitivity.py --dataset lffd
    python scripts/seed_sensitivity.py --report

Runs go to results/<dataset>/seed<a>-<b>-<c>/<branch>/ and never touch the
reported branch folders. The (1, 2, 3) triplet is read from those folders rather
than recomputed.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRIPLETS = [(1, 2, 3), (21, 22, 23), (31, 32, 33), (41, 42, 43), (51, 52, 53)]
BRANCHES = ["agent_blur", "agent_lighting", "agent_occlusion"]
N_BOOT = 2000


def tag(triplet):
    return "seed" + "-".join(str(s) for s in triplet)


def run_dataset(dataset, force=False):
    os.environ["MASFACE_DATASET"] = dataset
    from masface import (config, data, degradation, metrics, pipeline, quality,
                         results, runtime)
    from masface.detection import Detector
    from masface.recognition import MagFaceEmbedder

    config.set_dataset(dataset)
    split = data.load_split()
    calib = quality.QualityCalibrator.load()
    labels = data.gallery_label_order(split)
    probes = split[split.role == "probe"].reset_index(drop=True)
    probe_labels = probes.identity.to_numpy()

    pending = []
    for triplet in TRIPLETS[1:]:                 # (1,2,3) already exists
        for branch, seed in zip(BRANCHES, triplet):
            name = f"{tag(triplet)}/{branch}"
            if force or not (config.RESULTS_DIR / name / "results.npz").exists():
                pending.append((triplet, branch, seed))
    if not pending:
        print(f"[{dataset}] all {3 * (len(TRIPLETS) - 1)} seed runs present")
        return

    detector, embedder = Detector(), MagFaceEmbedder()
    templates = pipeline.load_or_build_templates(detector, embedder, split, labels)

    for triplet, branch, seed in pending:
        spec = config.AGENTS[branch]
        name = f"{tag(triplet)}/{branch}"
        print(f"[{dataset}] {name}: {spec['family']} severity {spec['severity']} seed {seed}")
        degrade = degradation.make_degrader(spec["family"], spec["severity"], seed)
        aligned, detected, _ = pipeline.run_detection(
            detector, probes, degrade=degrade, desc=name)
        emb, norm = pipeline.embed_frame(embedder, aligned, detected, desc="embed")
        q = calib.transform(norm)
        q[~detected] = 0.0
        sim = emb @ templates.T
        sim[~detected] = -1.0
        summary, _ = metrics.evaluate(name, sim, probe_labels, labels, usable=detected)
        results.save_agent_results(
            name, probe_ids=probes.sample_id.to_numpy(), probe_labels=probe_labels,
            gallery_labels=np.array(labels), detected=detected, quality=q,
            norm=norm, sim=sim,
            extra={"family": spec["family"], "severity": spec["severity"],
                   "seed": seed, "triplet": list(triplet),
                   "rank1": summary["rank-1"], "eer": summary["EER"],
                   "role": "seed sensitivity"})
        print(f"    rank-1 {summary['rank-1']:.4f}  detection {detected.mean():.4f}")

    runtime.release(detector, embedder)


def analyse(dataset):
    from masface import fusion, metrics

    rows = []
    for triplet in TRIPLETS:
        paths = [ROOT / "results" / dataset / (b if triplet == TRIPLETS[0]
                                               else f"{tag(triplet)}/{b}")
                 for b in BRANCHES]
        if not all((p / "results.npz").exists() for p in paths):
            print(f"[{dataset}] {tag(triplet)} not run yet, skipping")
            continue
        D = [dict(np.load(p / "results.npz", allow_pickle=True)) for p in paths]
        labels = D[0]["probe_labels"].astype(str)
        gallery = D[0]["gallery_labels"].astype(str)
        det = [d["detected"].astype(bool) for d in D]
        ok = [metrics.correct_at_rank(d["sim"], labels, gallery, 1, dd)
              for d, dd in zip(D, det)]
        sims = [d["sim"] for d in D]
        quals = [d["quality"] for d in D]

        best_i = int(np.argmax([o.mean() for o in ok]))
        row = {"dataset": dataset, "triplet": tag(triplet).replace("seed", ""),
               "is paper run": triplet == TRIPLETS[0]}
        for b, o, dd in zip(BRANCHES, ok, det):
            row[f"{b} rank-1"] = float(o.mean())
            row[f"{b} FTA"] = float((~dd).mean())
        row["best branch"] = BRANCHES[best_i]
        row["best branch rank-1"] = float(ok[best_i].mean())

        for rule in ("equal vote", "z-norm equal"):
            sim, usable = fusion.STRATEGIES[rule](sims, quals, det)
            hit = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
            row[f"{rule} rank-1"] = float(hit.mean())
            if rule == "equal vote":
                row["gain (pp)"] = (float(hit.mean()) - ok[best_i].mean()) * 100
                lo, hi = metrics.bootstrap_ci_diff(hit, ok[best_i], n_boot=N_BOOT, seed=0)
                row["gain CI low (pp)"], row["gain CI high (pp)"] = lo * 100, hi * 100
                _, _, p = metrics.mcnemar(hit, ok[best_i])
                row["McNemar p"] = p
        rows.append(row)
    return pd.DataFrame(rows)


def report():
    per, summ = [], []
    for ds in ("kinect", "lffd"):
        df = analyse(ds)
        if df.empty:
            continue
        per.append(df)
        cols = ([f"{b} rank-1" for b in BRANCHES]
                + ["best branch rank-1", "equal vote rank-1", "z-norm equal rank-1",
                   "gain (pp)"])
        for c in cols:
            v = df[c].to_numpy(dtype=float)
            summ.append({"dataset": ds, "quantity": c, "n triplets": len(v),
                         "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else 0.0,
                         "min": v.min(), "max": v.max(), "range": v.max() - v.min(),
                         "paper run (1-2-3)": float(df.iloc[0][c])})
    if not per:
        print("nothing to report yet")
        return
    per = pd.concat(per, ignore_index=True)
    summ = pd.DataFrame(summ)
    (ROOT / "findings").mkdir(exist_ok=True)
    per.to_csv(ROOT / "findings" / "13_seed_sensitivity.csv", index=False)
    summ.to_csv(ROOT / "findings" / "13_seed_sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 260)
    print("\n--- per triplet ---")
    print(per.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- spread over the 5 triplets ---")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nwrote findings/13_seed_sensitivity.csv and _summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kinect", "lffd"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.dataset:
        run_dataset(args.dataset, force=args.force)
    if args.report or not args.dataset:
        report()
