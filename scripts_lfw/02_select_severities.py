"""Step 2 — choose the branch severities on held-out identities.

    python scripts_lfw/02_select_severities.py
    python scripts_lfw/02_select_severities.py --max-probes 600     # faster
    python scripts_lfw/02_select_severities.py --severities 0.4 0.6 0.8 1.0

Kinect and LFFD tune severities on session 1 and report on session 2. LFW has no
sessions, so the disjoint pool of identities with 5-10 images plays that role:
none of them appears in the test split, so nothing measured here leaks into the
reported numbers.

Each (family, severity) is measured once and cached, then the 3-family teams are
scored offline from those cached score matrices.

Selecting by fusion gain alone fails when the validation task is saturated: if
the fused system already sits at the oracle ceiling at every severity, the gain
surface is flat and the search returns mild severities that leave no headroom on
the test set. The default criterion is therefore a *difficulty band* — keep, per
family, the severities that put the branch alone inside [--band lo hi] rank-1,
then rank the surviving teams by gain. --select gain ranks by fusion gain alone.
"""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from _common import ROOT, use, detect, BRANCHES

CORE = ["blur", "illumination", "occlusion"]
FAMILY_TO_BRANCH = {"blur": "agent_blur", "illumination": "agent_lighting",
                    "occlusion": "agent_occlusion"}
SEEDS = {"blur": 1, "illumination": 2, "occlusion": 3}


def balanced_probes(frame, per_id, seed=42):
    return (frame.sample(frac=1.0, random_state=seed)
                 .groupby("identity", sort=False).head(per_id)
                 .sort_values("sample_id").reset_index(drop=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--severities", nargs="+", type=float,
                    default=[round(0.2 + 0.1 * i, 1) for i in range(9)])
    ap.add_argument("--max-probes", type=int, default=800,
                    help="identity-balanced cap on validation probes")
    ap.add_argument("--min-detection", type=float, default=0.90)
    ap.add_argument("--criterion", choices=["z-norm equal", "equal vote", "quality weighted"],
                    default="z-norm equal")
    ap.add_argument("--select", choices=["band", "gain"], default="band",
                    help="band: keep severities whose branch rank-1 falls in --band, "
                         "then rank by gain. gain: rank every combination by gain only.")
    ap.add_argument("--band", nargs=2, type=float, default=[0.75, 0.90],
                    metavar=("LO", "HI"),
                    help="target rank-1 range for a branch on its own")
    args = ap.parse_args()

    config = use("lfw_id")
    from masface import degradation, fusion, metrics, pipeline, quality
    from masface.detection import Detector
    from masface.recognition import MagFaceEmbedder
    from masface import runtime

    art = config.ARTIFACTS_DIR
    split = pd.read_csv(art / "split_validation.csv", dtype={"identity": str, "role": str})
    gal = split[split.role == "gallery"].reset_index(drop=True)
    prb_all = split[split.role == "probe"].reset_index(drop=True)

    per_id = max(1, args.max_probes // max(1, gal.identity.nunique()))
    probes = balanced_probes(prb_all, per_id)
    labels = sorted(gal.identity.unique().tolist())
    probe_labels = probes.identity.to_numpy()
    print(f"validation: {len(gal)} identities | {len(probes)} probes "
          f"(of {len(prb_all)}, {per_id} per identity)")

    stress_art = art / "stress_validation"
    runs_dir = stress_art / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir = config.RESULTS_DIR / "stress_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    detector, embedder = Detector(), MagFaceEmbedder()
    try:
        tpath = stress_art / "templates.npz"
        if tpath.exists():
            z = np.load(tpath, allow_pickle=True)
            templates = z["templates"]
            assert list(z["labels"]) == labels, "cached validation templates do not match"
            print(f"templates: loaded {templates.shape} from cache")
        else:
            a, d, _ = detect(detector, gal, desc="validation gallery detect")
            e, _ = pipeline.embed_frame(embedder, a, d, desc="validation gallery embed")
            templates = pipeline.build_templates(gal, e, d, labels)
            np.savez_compressed(tpath, templates=templates, labels=np.asarray(labels))
            print(f"templates: built {templates.shape} | gallery detection {d.mean():.3f}")

        def run_pass(key, degrade):
            path = runs_dir / f"{key}.npz"
            if path.exists():
                z = np.load(path)
                if len(z["det"]) == len(probes):
                    return {"sim": z["sim"], "norm": z["norm"], "det": z["det"].astype(bool)}
            a, d, _ = detect(detector, probes, degrade=degrade, desc=key)
            e, n = pipeline.embed_frame(embedder, a, d, desc="embed")
            sim = e @ templates.T
            sim[~d] = -1.0
            np.savez_compressed(path, sim=sim, norm=n, det=np.asarray(d))
            return {"sim": sim, "norm": n, "det": np.asarray(d, dtype=bool)}

        clean = run_pass("clean", None)
        RUNS = {}
        for fam, sev in product(CORE, args.severities):
            RUNS[(fam, sev)] = run_pass(f"{fam}_{sev:.2f}",
                                        degradation.make_degrader(fam, sev, seed=SEEDS[fam]))
    finally:
        runtime.finish(detector, embedder, shutdown=False, verbose=False)

    LAB = np.array(labels)
    clean["ok"] = metrics.correct_at_rank(clean["sim"], probe_labels, LAB, 1, clean["det"])
    for r in RUNS.values():
        r["ok"] = metrics.correct_at_rank(r["sim"], probe_labels, LAB, 1, r["det"])

    pool = np.concatenate([clean["norm"][clean["det"]]] +
                          [r["norm"][r["det"]] for r in RUNS.values() if r["det"].any()])
    calib = quality.QualityCalibrator().fit(pool, fitted_on="lfw validation clean+degraded")
    for r in RUNS.values():
        r["q"] = calib.transform(r["norm"])
        r["q"][~r["det"]] = 0.0

    sweep = pd.DataFrame([{
        "family": fam, "severity": sev,
        "rank-1 alone": float(r["ok"].mean()),
        "detection rate": float(r["det"].mean()),
        "mean feature norm": float(r["norm"][r["det"]].mean()) if r["det"].any() else np.nan,
    } for (fam, sev), r in RUNS.items()]).sort_values(["family", "severity"])
    sweep["clean rank-1"] = float(clean["ok"].mean())
    sweep.to_csv(out_dir / "sweep.csv", index=False)
    print(f"\nclean rank-1 on validation: {clean['ok'].mean():.4f}")
    print(sweep.to_string(index=False))

    def score_team(members):
        rs = [RUNS[m] for m in members]
        sims, qs, ds = [r["sim"] for r in rs], [r["q"] for r in rs], [r["det"] for r in rs]
        oks = [r["ok"] for r in rs]
        best = max(float(o.mean()) for o in oks)
        row = {"team": " + ".join(f"{f}@{s:.2f}" for f, s in members),
               "best branch": best,
               "oracle": fusion.oracle_ceiling(oks),
               "min detection": min(float(d.mean()) for d in ds)}
        for name in ("equal vote", "z-norm equal", "quality weighted"):
            fsim, usable = fusion.STRATEGIES[name](sims, qs, ds)
            row[name] = float(metrics.correct_at_rank(fsim, probe_labels, LAB, 1, usable).mean())
        row["gain"] = row[args.criterion] - best
        return row

    # --- which severities each family is allowed to contribute ---------------
    lo, hi = sorted(args.band)
    mid = (lo + hi) / 2.0
    allowed, diagnosis = {}, []
    for fam in CORE:
        rows_f = [(sev, float(RUNS[(fam, sev)]["ok"].mean()),
                   float(RUNS[(fam, sev)]["det"].mean())) for sev in args.severities]
        usable = [r for r in rows_f if r[2] >= args.min_detection] or rows_f
        if args.select == "gain":
            allowed[fam] = [s for s, _, _ in usable]
            note = "all usable severities (--select gain)"
        else:
            inband = [r for r in usable if lo <= r[1] <= hi]
            if inband:
                allowed[fam] = [s for s, _, _ in inband]
                note = f"{len(inband)} severity/severities inside the band"
            else:
                pick = min(usable, key=lambda r: abs(r[1] - mid))
                allowed[fam] = [pick[0]]
                note = (f"band unreachable at detection >= {args.min_detection:.2f}; "
                        f"closest is {pick[0]:.2f} at rank-1 {pick[1]:.3f}")
        diagnosis.append({"family": fam, "candidates": ", ".join(f"{s:.2f}" for s in allowed[fam]),
                          "note": note})

    print(f"\nseverity candidates (target branch rank-1 {lo:.2f}-{hi:.2f}, "
          f"detection >= {args.min_detection:.2f})")
    print(pd.DataFrame(diagnosis).to_string(index=False))
    if any("unreachable" in d["note"] for d in diagnosis):
        print("NOTE: for at least one family the branch stays too accurate before the "
              "detector starts failing. On such a family difficulty arrives as lost "
              "detections rather than lost matches; lower --min-detection to admit it.")

    rows = [score_team(tuple(zip(CORE, combo)))
            for combo in product(*[allowed[f] for f in CORE])]
    teams = (pd.DataFrame(rows)
             .assign(room=lambda d: d["oracle"] - d["best branch"])
             .sort_values(["gain", "room"], ascending=False).reset_index(drop=True))
    teams.to_csv(out_dir / "teams.csv", index=False)
    print(f"\n{len(teams)} candidate teams scored")
    print(teams.head(5).to_string(index=False))

    ok = teams[teams["min detection"] >= args.min_detection]
    if ok.empty:
        print(f"\nno team keeps detection >= {args.min_detection}; relaxing the constraint")
        ok = teams
    winner = ok.iloc[0]
    sev = {f: float(part.split("@")[1])
           for f, part in zip(CORE, winner["team"].split(" + "))}

    agents = {FAMILY_TO_BRANCH[f]: {"family": f, "severity": sev[f], "seed": SEEDS[f]}
              for f in CORE}
    (out_dir / "selected_agents.json").write_text(json.dumps({
        "dataset": "lfw_id",
        "selected_on": "held-out identities with 5-10 images (never in the test split)",
        "criterion": args.criterion,
        "selection": args.select,
        "difficulty_band": [lo, hi],
        "min_detection": args.min_detection,
        "validation_probes": int(len(probes)),
        "branch_rank1_alone": {f: float(RUNS[(f, sev[f])]["ok"].mean()) for f in CORE},
        "agents": agents,
    }, indent=2))

    print("\nselected team")
    print(f"  {winner['team']}")
    print(f"  best branch {winner['best branch']:.4f} | {args.criterion} "
          f"{winner[args.criterion]:.4f} | gain {winner['gain']:+.4f} | "
          f"oracle {winner['oracle']:.4f} | room {winner['oracle'] - winner['best branch']:+.4f}")
    if winner["oracle"] - winner["best branch"] < 0.01:
        print("  WARNING: less than one point of headroom on validation. The branches are "
              "still too easy for the fusion rules to separate; widen --band downward "
              "(e.g. --band 0.60 0.80) or lower --min-detection.")
    print(f"\nwritten: {(out_dir / 'selected_agents.json').relative_to(ROOT)}")
    print("Branch order for the report: " + ", ".join(BRANCHES))


if __name__ == "__main__":
    main()
