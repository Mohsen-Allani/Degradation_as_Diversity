"""Same-family control: does the fusion gain come from diversity or from averaging?

The main experiment fuses three branches that fail differently (blur, lighting,
occlusion). This control replaces them with three branches that fail the same
way: one degradation family at that family's selected severity, differing only in
the jitter seed and in the draws that seed controls (dark or bright for lighting,
eyes or mouth for occlusion). Teams are compared on the accuracy they reach, not
only on the gain over their own best member.

One control team per family per dataset. Member 1 is the reported branch itself,
reused rather than re-degraded; members 2 and 3 are seeds 11 and 12, which are
the only new GPU passes.

    python scripts/ablation_samefamily.py --dataset kinect
    python scripts/ablation_samefamily.py --dataset lffd
    python scripts/ablation_samefamily.py --report        # after both datasets

Runs are written to results/<dataset>/ctrl_<family>_seed<N>/ and never touch the
reported branch folders.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXTRA_SEEDS = [11, 12]
# family -> the reported branch for that family, reused as member 1
BASE_AGENT = {"blur": "agent_blur",
              "illumination": "agent_lighting",
              "occlusion": "agent_occlusion"}
FAMILIES = list(BASE_AGENT)
HETERO = ["agent_blur", "agent_lighting", "agent_occlusion"]
N_BOOT = 2000
RNG_SEED = 0

# Display labels: the paper calls the illumination family "lighting".
FAMILY_LABEL = {"blur": "blur", "illumination": "lighting", "occlusion": "occlusion"}


# --- GPU half ---------------------------------------------------------------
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

    pending = [(fam, seed) for fam in FAMILIES for seed in EXTRA_SEEDS
            if force or not (config.RESULTS_DIR / f"ctrl_{fam}_seed{seed}"
                             / "results.npz").exists()]
    if not pending:
        print(f"[{dataset}] all {len(FAMILIES) * len(EXTRA_SEEDS)} control runs present")
        return

    detector, embedder = Detector(), MagFaceEmbedder()
    templates = pipeline.load_or_build_templates(detector, embedder, split, labels)

    for fam, seed in pending:
        severity = config.AGENTS[BASE_AGENT[fam]]["severity"]
        name = f"ctrl_{fam}_seed{seed}"
        print(f"[{dataset}] {name}: {FAMILY_LABEL[fam]} severity {severity} seed {seed}")
        degrade = degradation.make_degrader(fam, severity, seed)
        aligned, detected, _ = pipeline.run_detection(
            detector, probes, degrade=degrade, desc=f"{name} detect")
        emb, norm = pipeline.embed_frame(embedder, aligned, detected, desc=f"{name} embed")
        q = calib.transform(norm)
        q[~detected] = 0.0
        sim = emb @ templates.T
        sim[~detected] = -1.0
        summary, _ = metrics.evaluate(name, sim, probe_labels, labels, usable=detected)
        results.save_agent_results(
            name,
            probe_ids=probes.sample_id.to_numpy(), probe_labels=probe_labels,
            gallery_labels=np.array(labels), detected=detected, quality=q,
            norm=norm, sim=sim,
            extra={"family": fam, "severity": severity, "seed": seed,
                   "rank1": summary["rank-1"], "eer": summary["EER"],
                   "role": "same-family control"})
        print(f"    rank-1 {summary['rank-1']:.4f}  detection {detected.mean():.4f}")

    runtime.release(detector, embedder)


# --- analysis half (no GPU) -------------------------------------------------
def _load(ds, run):
    p = ROOT / "results" / ds / run / "results.npz"
    return dict(np.load(p, allow_pickle=True)) if p.exists() else None


def _team(ds, runs):
    from masface import metrics
    D = [_load(ds, r) for r in runs]
    if any(d is None for d in D):
        return None
    labels = D[0]["probe_labels"].astype(str)
    gallery = D[0]["gallery_labels"].astype(str)
    ok = [metrics.correct_at_rank(d["sim"], labels, gallery, 1, d["detected"].astype(bool))
          for d in D]
    return {"D": D, "labels": labels, "gallery": gallery, "ok": ok,
            "det": [d["detected"].astype(bool) for d in D],
            "sims": [d["sim"] for d in D], "quals": [d["quality"] for d in D]}


def _fused(t, rule):
    from masface import fusion, metrics
    sim, usable = fusion.STRATEGIES[rule](t["sims"], t["quals"], t["det"])
    ok = metrics.correct_at_rank(sim, t["labels"], t["gallery"], 1, usable)
    g, i = metrics.verification_scores(sim, t["labels"], t["gallery"])
    return ok, float(metrics.eer_far_frr(g, i)["eer"])


def _boot_ci(vectors, stat, n_boot=N_BOOT, alpha=0.05, seed=RNG_SEED):
    """Paired bootstrap over probes. ``stat`` maps resampled vectors to a scalar.

    Every quantity is resampled on the same probe indices, which is what makes a
    difference-of-gains interval valid: the teams scored the same probes.
    """
    rng = np.random.default_rng(seed)
    n = len(next(iter(vectors.values())))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = stat({k: v[idx] for k, v in vectors.items()})
    return (float(np.percentile(vals, 100 * alpha / 2)),
            float(np.percentile(vals, 100 * (1 - alpha / 2))))


def analyse(ds):
    from masface import metrics

    teams = {"heterogeneous": _team(ds, HETERO)}
    for fam in FAMILIES:
        runs = [BASE_AGENT[fam]] + [f"ctrl_{fam}_seed{s}" for s in EXTRA_SEEDS]
        teams[f"same-family {FAMILY_LABEL[fam]}"] = _team(ds, runs)
    if teams["heterogeneous"] is None:
        return None, None

    rows, members = [], []
    for tag, t in teams.items():
        if t is None:
            print(f"[{ds}] {tag}: control not run yet, skipping")
            continue
        best_i = int(np.argmax([o.mean() for o in t["ok"]]))
        ok_best = t["ok"][best_i]
        ok_eq, eer_eq = _fused(t, "equal vote")
        ok_zn, eer_zn = _fused(t, "z-norm equal")

        all_wrong = ~np.logical_or.reduce(t["ok"])
        # An all-wrong probe is a detection failure if no member found a face at
        # all; otherwise at least one member produced an answer and got it wrong.
        no_face = ~np.logical_or.reduce(t["det"])
        gain = float(ok_eq.mean() - ok_best.mean())
        lo, hi = metrics.bootstrap_ci_diff(ok_eq, ok_best, n_boot=N_BOOT, seed=RNG_SEED)
        _, _, p = metrics.mcnemar(ok_eq, ok_best)

        for j, (o, d) in enumerate(zip(t["ok"], t["det"])):
            members.append({"dataset": ds, "team": tag, "member": j + 1,
                            "rank-1": float(o.mean()), "FTA": float((~d).mean()),
                            "is best member": j == best_i})
        rows.append({
            "dataset": ds, "team": tag,
            "best member rank-1": float(ok_best.mean()),
            "equal vote rank-1": float(ok_eq.mean()), "equal vote EER": eer_eq,
            "z-norm equal rank-1": float(ok_zn.mean()), "z-norm equal EER": eer_zn,
            "gain (pp)": gain * 100,
            "gain CI low (pp)": lo * 100, "gain CI high (pp)": hi * 100,
            "McNemar p": p,
            "oracle ceiling": float(np.logical_or.reduce(t["ok"]).mean()),
            "all three wrong": int(all_wrong.sum()),
            "  of which no face found": int((all_wrong & no_face).sum()),
            "  of which misidentified": int((all_wrong & ~no_face).sum()),
            "_ok_eq": ok_eq, "_ok_best": ok_best})

    df = pd.DataFrame(rows)

    # heterogeneous gain minus each control gain, paired bootstrap on the same probes
    het = df[df.team == "heterogeneous"].iloc[0]
    diffs = []
    for _, r in df[df.team != "heterogeneous"].iterrows():
        v = {"he": het["_ok_eq"], "hb": het["_ok_best"],
             "ce": r["_ok_eq"], "cb": r["_ok_best"]}
        stat = lambda x: (x["he"].mean() - x["hb"].mean()) - (x["ce"].mean() - x["cb"].mean())
        lo, hi = _boot_ci(v, stat)
        diffs.append({"dataset": ds, "control team": r["team"],
                      "heterogeneous gain (pp)": het["gain (pp)"],
                      "control gain (pp)": r["gain (pp)"],
                      "difference (pp)": het["gain (pp)"] - r["gain (pp)"],
                      "difference CI low (pp)": lo * 100,
                      "difference CI high (pp)": hi * 100})

    return (df.drop(columns=[c for c in df.columns if c.startswith("_")]),
            pd.DataFrame(members), pd.DataFrame(diffs))


def report():
    tables, memb, diffs = [], [], []
    for ds in ("kinect", "lffd"):
        out = analyse(ds)
        if out[0] is None:
            continue
        t, m, d = out
        tables.append(t); memb.append(m); diffs.append(d)
    if not tables:
        print("nothing to report yet")
        return

    t = pd.concat(tables, ignore_index=True)
    m = pd.concat(memb, ignore_index=True)
    d = pd.concat(diffs, ignore_index=True)
    outdir = ROOT / "findings"
    outdir.mkdir(exist_ok=True)
    t.to_csv(outdir / "10_samefamily_control.csv", index=False)
    m.to_csv(outdir / "10_samefamily_members.csv", index=False)
    d.to_csv(outdir / "10_samefamily_gain_difference.csv", index=False)

    pd.set_option("display.width", 250)
    print("\n--- teams ---");   print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- members ---"); print(m.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- heterogeneous gain minus control gain ---")
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote 3 files to {outdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kinect", "lffd"])
    ap.add_argument("--force", action="store_true", help="recompute existing control runs")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.dataset:
        run_dataset(args.dataset, force=args.force)
    if args.report or not args.dataset:
        report()
