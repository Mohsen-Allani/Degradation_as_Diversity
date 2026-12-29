"""Step 4 — score every fusion strategy and test whether the gain is real.

    python scripts_lfw/04_fusion.py                       # lfw_id
    python scripts_lfw/04_fusion.py --dataset kinect --allow-overwrite

Same computation as notebook 05, run headless. For lfw_id it writes into
results/lfw_id/. For kinect and lffd it refuses to write unless
--allow-overwrite is given, so that their saved CSVs are not modified.

Outputs (in results/<dataset>/):
  singles.csv            baseline and each branch alone
  complementarity.csv    how many branches got each probe right
  fusion_summary.csv     all ten strategies, best first
  fusion_gains.csv       gain vs best branch, vs equal vote, headroom captured
  fusion_significance.csv McNemar + bootstrap CI against the best single branch
  cmc.csv                CMC curves for the report figures
"""

import argparse

import numpy as np
import pandas as pd

from _common import ROOT, use, BRANCHES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lfw_id", choices=["lfw_id", "kinect", "lffd"])
    ap.add_argument("--allow-overwrite", action="store_true")
    args = ap.parse_args()

    if args.dataset != "lfw_id" and not args.allow_overwrite:
        raise SystemExit(f"refusing to rewrite results/{args.dataset}/ "
                         "(pass --allow-overwrite if that is really what you want)")

    config = use(args.dataset)
    from masface import fusion, metrics, results

    base, _ = results.load_agent_results("baseline")
    runs = {a: results.load_agent_results(a)[0] for a in BRANCHES}
    probe_labels = base["probe_labels"]
    labels = list(base["gallery_labels"])

    for a, d in runs.items():
        assert np.array_equal(d["probe_ids"], base["probe_ids"]), f"{a}: probe order differs"
        assert np.array_equal(d["gallery_labels"], base["gallery_labels"]), f"{a}: gallery order differs"

    sims = [runs[a]["sim"] for a in BRANCHES]
    quals = [runs[a]["quality"] for a in BRANCHES]
    dets = [runs[a]["detected"].astype(bool) for a in BRANCHES]

    OK, curves, rows = {}, {}, []
    systems = [("baseline", base["sim"], base["detected"].astype(bool))] + \
              [(a, runs[a]["sim"], dets[i]) for i, a in enumerate(BRANCHES)]
    for name, sim, det in systems:
        s, c = metrics.evaluate(name, sim, probe_labels, labels, usable=det)
        s["face found"] = float(det.mean())
        s["kind"] = "baseline" if name == "baseline" else "branch"
        OK[name] = c["ok1"]
        curves[name] = c["cmc"]
        rows.append(s)
    singles = pd.DataFrame(rows)
    singles.to_csv(config.RESULTS_DIR / "singles.csv", index=False)
    print(singles[["system", "face found", "rank-1", "rank-5", "EER", "errors"]].to_string(index=False))

    best_branch = max(BRANCHES, key=lambda a: OK[a].mean())
    best_single = float(OK[best_branch].mean())
    oracle = fusion.oracle_ceiling([OK[a] for a in BRANCHES])
    room = oracle - best_single

    A = np.stack([OK[a] for a in BRANCHES])
    n_right = A.sum(0)
    comp = pd.DataFrame({
        "branches correct": ["none", "one", "two", "all three"],
        "probes": [int((n_right == k).sum()) for k in range(4)],
        "share": [float((n_right == k).mean()) for k in range(4)],
    })
    comp.to_csv(config.RESULTS_DIR / "complementarity.csv", index=False)
    print(f"\nbest branch {best_branch} {best_single:.4f} | oracle {oracle:.4f} | room {room:.4f}")
    print(comp.to_string(index=False))

    frows = []
    for name in fusion.PAPER_STRATEGIES:
        fn = fusion.STRATEGIES[name]
        fsim, usable = fn(sims, quals, dets)
        s, c = metrics.evaluate(name, fsim, probe_labels, labels, usable=usable)
        s["kind"] = "fusion"
        OK[name] = c["ok1"]
        curves[name] = c["cmc"]
        frows.append(s)
    fused = pd.DataFrame(frows).sort_values("rank-1", ascending=False).reset_index(drop=True)
    fused.to_csv(config.RESULTS_DIR / "fusion_summary.csv", index=False)
    print("\n" + fused[["system", "rank-1", "rank-5", "EER", "AUC", "errors"]].to_string(index=False))

    equal_r1 = float(OK["equal vote"].mean())
    gains = pd.DataFrame([{
        "strategy": n,
        "rank-1": float(OK[n].mean()),
        "gain vs best branch": float(OK[n].mean()) - best_single,
        "gain vs equal vote": float(OK[n].mean()) - equal_r1,
        "headroom captured": (float(OK[n].mean()) - best_single) / room if room > 0 else np.nan,
        "errors removed": int((~OK[best_branch]).sum() - (~OK[n]).sum()),
    } for n in fusion.PAPER_STRATEGIES]).sort_values("gain vs best branch", ascending=False)
    gains["best branch"] = best_branch
    gains["oracle"] = oracle
    gains.to_csv(config.RESULTS_DIR / "fusion_gains.csv", index=False)

    sig = []
    for name in fused.system:
        a_only, b_only, p = metrics.mcnemar(OK[best_branch], OK[name])
        lo, hi = metrics.bootstrap_ci_diff(OK[name], OK[best_branch])
        sig.append({"strategy": name,
                    "gain": float(OK[name].mean() - best_single),
                    "95% CI low": lo, "95% CI high": hi,
                    "probes rescued": b_only, "probes broken": a_only,
                    "p-value": p,
                    "verdict": "real gain" if (p < 0.05 and lo > 0) else
                               ("real loss" if (p < 0.05 and hi < 0) else "noise")})
    pd.DataFrame(sig).to_csv(config.RESULTS_DIR / "fusion_significance.csv", index=False)
    print("\n" + pd.DataFrame(sig).to_string(index=False))

    cmc = pd.DataFrame({"rank": np.arange(1, len(next(iter(curves.values()))) + 1)})
    for name, c in curves.items():
        cmc[name] = c
    cmc.to_csv(config.RESULTS_DIR / "cmc.csv", index=False)
    print(f"\nCSVs written to {config.RESULTS_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
