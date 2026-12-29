"""Two degradation families applied to the same probe at once.

Each pair (blur+lighting, blur+occlusion, lighting+occlusion) is applied to every
probe at the two families' selected severities and run as a single-branch system,
to measure how much worse a doubly degraded view is than the single-family
branches it is built from. No fusion here; see scripts/team_absolute.py for the
team that fuses these three runs.

The two operators are applied in a fixed order (that of config.AGENTS), each
drawing from its own per-probe RNG, so the result is deterministic and the first
operator's output is what the second one sees.

    python scripts/joint_degradations.py --dataset kinect
    python scripts/joint_degradations.py --report

Runs go to results/<dataset>/joint_<famA>+<famB>/.
"""

import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BRANCHES = ["agent_blur", "agent_lighting", "agent_occlusion"]
SHORT = {"agent_blur": "blur", "agent_lighting": "lighting", "agent_occlusion": "occlusion"}
PAIRS = list(itertools.combinations(BRANCHES, 2))


def pair_name(pair):
    return "joint_" + "+".join(SHORT[b] for b in pair)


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

    pending = [p for p in PAIRS
            if force or not (config.RESULTS_DIR / pair_name(p) / "results.npz").exists()]
    if not pending:
        print(f"[{dataset}] all {len(PAIRS)} joint runs present")
        return

    detector, embedder = Detector(), MagFaceEmbedder()
    templates = pipeline.load_or_build_templates(detector, embedder, split, labels)

    for pair in pending:
        name = pair_name(pair)
        ops = [degradation.agent_degrader(b) for b in pair]
        sev = " + ".join(f"{SHORT[b]}@{config.AGENTS[b]['severity']:.1f}" for b in pair)
        print(f"[{dataset}] {name}: {sev}")

        def both(img, sample_id, ops=ops):
            for op in ops:
                img = op(img, sample_id)
            return img

        aligned, detected, _ = pipeline.run_detection(
            detector, probes, degrade=both, desc=name)
        emb, norm = pipeline.embed_frame(embedder, aligned, detected, desc="embed")
        q = calib.transform(norm)
        q[~detected] = 0.0
        sim = emb @ templates.T
        sim[~detected] = -1.0
        summary, _ = metrics.evaluate(name, sim, probe_labels, labels, usable=detected)
        results.save_agent_results(
            name, probe_ids=probes.sample_id.to_numpy(), probe_labels=probe_labels,
            gallery_labels=np.array(labels), detected=detected, quality=q, norm=norm,
            sim=sim,
            extra={"families": [SHORT[b] for b in pair],
                   "severities": [config.AGENTS[b]["severity"] for b in pair],
                   "rank1": summary["rank-1"], "eer": summary["EER"],
                   "role": "joint degradation"})
        print(f"    rank-1 {summary['rank-1']:.4f} EER {summary['EER']:.4f} "
              f"detection {detected.mean():.4f}")

    runtime.release(detector, embedder)


def report():
    from masface import metrics

    rows = []
    for ds in ("kinect", "lffd"):
        base = ROOT / "results" / ds

        def stats(folder):
            p = base / folder / "results.npz"
            if not p.exists():
                return None
            d = dict(np.load(p, allow_pickle=True))
            labels = d["probe_labels"].astype(str)
            gallery = d["gallery_labels"].astype(str)
            det = d["detected"].astype(bool)
            ok = metrics.correct_at_rank(d["sim"], labels, gallery, 1, det)
            g, i = metrics.verification_scores(d["sim"], labels, gallery)
            return {"rank-1": float(ok.mean()), "FTA": float((~det).mean()),
                    "EER": float(metrics.eer_far_frr(g, i)["eer"])}

        singles = {b: stats(b) for b in BRANCHES}
        for pair in PAIRS:
            j = stats(pair_name(pair))
            if j is None or any(singles[b] is None for b in pair):
                continue
            better = max(singles[b]["rank-1"] for b in pair)
            worse = min(singles[b]["rank-1"] for b in pair)
            rows.append({
                "dataset": ds, "joint": " + ".join(SHORT[b] for b in pair),
                "joint rank-1": j["rank-1"], "joint FTA": j["FTA"], "joint EER": j["EER"],
                **{f"{SHORT[b]} alone rank-1": singles[b]["rank-1"] for b in pair},
                "vs better single (pp)": (j["rank-1"] - better) * 100,
                "vs weaker single (pp)": (j["rank-1"] - worse) * 100})
    if not rows:
        print("nothing to report yet")
        return
    df = pd.DataFrame(rows)
    (ROOT / "findings").mkdir(exist_ok=True)
    out = ROOT / "findings" / "15_joint_degradations.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {out}")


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
