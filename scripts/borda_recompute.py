"""The Borda row of Table 5, and the rank-1 spread across the fusion rules.

``fusion.borda_rank`` is the plain Borda count of Ho, Hull and Srihari (1994):
every branch that saw a face contributes its full ranking, unweighted. The
quality-weighted variant, ``borda quality``, is reported here alongside it for
comparison but is excluded from the paper's tables.

Recomputes, for both datasets and with no GPU:

* the Borda row of Table 5 (rank-1, rank-5, EER, FTA) under both rules;
* Borda against the best single branch: exact McNemar and a paired bootstrap CI;
* the rank-1 spread over the nine combination rules and over the eight
  score-level rules.

    python scripts/borda_recompute.py

Writes findings/19_borda_plain.csv and findings/20_rule_spread.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from masface import fusion, metrics  # noqa: E402

BRANCHES = ["agent_blur", "agent_lighting", "agent_occlusion"]
DS = {"kinect": "KinectFaceDB", "lffd": "LFFD"}
N_BOOT = 2000


def load(ds):
    D = {n: dict(np.load(ROOT / "results" / ds / n / "results.npz", allow_pickle=True))
         for n in BRANCHES}
    labels = D[BRANCHES[0]]["probe_labels"].astype(str)
    gallery = D[BRANCHES[0]]["gallery_labels"].astype(str)
    return (D, labels, gallery,
            [D[b]["sim"] for b in BRANCHES],
            [D[b]["quality"] for b in BRANCHES],
            [D[b]["detected"].astype(bool) for b in BRANCHES])


def score(rule, sims, quals, dets, labels, gallery):
    sim, usable = fusion.STRATEGIES[rule](sims, quals, dets)
    ok1 = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
    ok5 = metrics.correct_at_rank(sim, labels, gallery, 5, usable)
    g, i = metrics.verification_scores(sim, labels, gallery)
    return {"rank-1": float(ok1.mean()), "rank-5": float(ok5.mean()),
            "EER": float(metrics.eer_far_frr(g, i)["eer"]),
            "FTA": float((~usable).mean())}, ok1


def main():
    borda_rows, spread_rows = [], []

    for ds in DS:
        D, labels, gallery, sims, quals, dets = load(ds)
        ok_branch = {b: metrics.correct_at_rank(D[b]["sim"], labels, gallery, 1,
                                                D[b]["detected"].astype(bool))
                     for b in BRANCHES}
        best_b = max(BRANCHES, key=lambda b: ok_branch[b].mean())

        # --- the Borda row, both rules ---
        for rule, tag in (("borda rank", "borda rank (plain, reported)"),
                          ("borda quality", "borda quality (not reported)")):
            st, ok = score(rule, sims, quals, dets, labels, gallery)
            _, _, p = metrics.mcnemar(ok, ok_branch[best_b])
            lo, hi = metrics.bootstrap_ci_diff(ok, ok_branch[best_b],
                                               n_boot=N_BOOT, seed=0)
            borda_rows.append({
                "dataset": DS[ds], "rule": tag, **st,
                "best branch": best_b,
                "best branch rank-1": float(ok_branch[best_b].mean()),
                "gain over best branch (pp)": (ok.mean() - ok_branch[best_b].mean()) * 100,
                "gain CI low (pp)": lo * 100, "gain CI high (pp)": hi * 100,
                "McNemar p": p})

        # --- rank-1 spread over each rule set ---
        r1 = {rule: score(rule, sims, quals, dets, labels, gallery)[0]["rank-1"]
              for rule in fusion.COMBINATION_STRATEGIES}
        for label, rules in (("nine combination rules", fusion.COMBINATION_STRATEGIES),
                             ("eight score-level rules", fusion.SCORE_LEVEL_STRATEGIES)):
            vals = {r: r1[r] for r in rules}
            lo_r = min(vals, key=vals.get)
            hi_r = max(vals, key=vals.get)
            spread_rows.append({
                "dataset": DS[ds], "rule set": label, "n rules": len(rules),
                "min rank-1": vals[lo_r], "set by (min)": lo_r,
                "max rank-1": vals[hi_r], "set by (max)": hi_r,
                "spread (pp)": (vals[hi_r] - vals[lo_r]) * 100})

    borda = pd.DataFrame(borda_rows)
    spread = pd.DataFrame(spread_rows)
    (ROOT / "findings").mkdir(exist_ok=True)
    borda.to_csv(ROOT / "findings" / "19_borda_plain.csv", index=False)
    spread.to_csv(ROOT / "findings" / "20_rule_spread.csv", index=False)

    pd.set_option("display.width", 250)
    print("--- Table 5, Borda row ---")
    print(borda.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n--- rank-1 spread across the rule sets ---")
    print(spread.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n--- spread, per dataset ---")
    for ds in DS.values():
        nine = spread[(spread.dataset == ds) & (spread["rule set"] == "nine combination rules")].iloc[0]
        eight = spread[(spread.dataset == ds) & (spread["rule set"] == "eight score-level rules")].iloc[0]
        print(f"  {ds}: nine rules span {nine['min rank-1']:.4f}-{nine['max rank-1']:.4f} "
              f"({nine['spread (pp)']:.2f} pp, min set by {nine['set by (min)']}); "
              f"eight score-level rules span {eight['min rank-1']:.4f}-{eight['max rank-1']:.4f} "
              f"({eight['spread (pp)']:.2f} pp)")
    print("\nwrote findings/19_borda_plain.csv and findings/20_rule_spread.csv")


if __name__ == "__main__":
    main()
