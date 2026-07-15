"""Leave-one-out team ablation and pairwise diversity, from saved score matrices.

No GPU, dataset or model weights: everything is recomputed from
results/<dataset>/<branch>/results.npz.

    python scripts/ablation_cpu.py

Writes findings/17_agent_ablation.csv and findings/18_pairwise_diversity.csv,
and prints both as LaTeX table bodies.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from masface import fusion, metrics  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "findings"
DATASETS = ["kinect", "lffd"]
AGENTS = ["agent_blur", "agent_lighting", "agent_occlusion"]
SHORT = {"agent_blur": "B", "agent_lighting": "I", "agent_occlusion": "O"}
NICE = {"agent_blur": "blur", "agent_lighting": "lighting",
        "agent_occlusion": "occlusion"}
STRATEGIES = ["equal vote", "z-norm equal"]


def load(ds):
    D = {a: np.load(RESULTS / ds / a / "results.npz", allow_pickle=True)
         for a in AGENTS}
    ref = D[AGENTS[0]]["probe_ids"]
    for a in AGENTS:
        if not np.array_equal(D[a]["probe_ids"], ref):
            raise RuntimeError(f"{ds}/{a}: probe order differs")
    labels = D[AGENTS[0]]["probe_labels"].astype(str)
    gallery = D[AGENTS[0]]["gallery_labels"].astype(str)
    return D, labels, gallery


def per_agent_correct(D, labels, gallery):
    return {a: metrics.correct_at_rank(D[a]["sim"], labels, gallery, 1,
                                       D[a]["detected"].astype(bool))
            for a in AGENTS}


# --- 1. team ablation -------------------------------------------------------
def team_ablation(ds, D, labels, gallery, ok):
    rows = []
    for size in (1, 2, 3):
        for team in itertools.combinations(AGENTS, size):
            best = max(float(ok[a].mean()) for a in team)
            oracle = float(np.stack([ok[a] for a in team]).any(axis=0).mean())
            row = {"dataset": ds, "team size": size,
                   "team": "+".join(SHORT[a] for a in team),
                   "members": ", ".join(NICE[a] for a in team),
                   "best member": best, "oracle": oracle}
            if size == 1:
                a = team[0]
                for s in STRATEGIES:
                    row[s] = float(ok[a].mean())
                row["gain vs best member"] = 0.0
            else:
                sims = [D[a]["sim"] for a in team]
                qual = [D[a]["quality"] for a in team]
                det = [D[a]["detected"].astype(bool) for a in team]
                for s in STRATEGIES:
                    sim, usable = fusion.STRATEGIES[s](sims, qual, det)
                    hit = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
                    row[s] = float(hit.mean())
                    if s == "equal vote":
                        row["gain vs best member"] = float(hit.mean()) - best
                        row["p vs best member"] = metrics.mcnemar(
                            hit, ok[max(team, key=lambda a: ok[a].mean())])[2]
            rows.append(row)
    return rows


# --- 2. pairwise diversity --------------------------------------------------
def pairwise_diversity(ds, ok):
    rows = []
    for i, j in itertools.combinations(AGENTS, 2):
        a, b = ok[i], ok[j]
        n11 = float((a & b).mean())
        n00 = float((~a & ~b).mean())
        n10 = float((a & ~b).mean())
        n01 = float((~a & b).mean())
        rows.append({
            "dataset": ds,
            "pair": f"{NICE[i]} / {NICE[j]}",
            "both correct": n11,
            "disagreement": n10 + n01,
            "double fault": n00,
            "pair oracle": 1.0 - n00,
            "Q statistic": (n11 * n00 - n01 * n10) / (n11 * n00 + n01 * n10 + 1e-12),
        })
    return rows


# --- 3. LaTeX ---------------------------------------------------------------
def latex_ablation(df):
    lines = []
    for ds in DATASETS:
        sub = df[(df.dataset == ds)].sort_values(["team size", "equal vote"])
        lines.append(f"% ---- {ds} ----")
        for _, r in sub.iterrows():
            if r["team size"] == 1:
                continue
            lines.append(
                f"{r['members']} & {r['best member']:.4f} & "
                f"{r['equal vote']:.4f} & {r['gain vs best member']*100:+.2f} & "
                f"{r['oracle']:.4f} \\\\")
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    ab, dv = [], []
    for ds in DATASETS:
        D, labels, gallery = load(ds)
        ok = per_agent_correct(D, labels, gallery)
        ab += team_ablation(ds, D, labels, gallery, ok)
        dv += pairwise_diversity(ds, ok)

    ab = pd.DataFrame(ab)
    dv = pd.DataFrame(dv)
    ab.to_csv(OUT / "17_agent_ablation.csv", index=False)
    dv.to_csv(OUT / "18_pairwise_diversity.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["dataset", "team", "best member", "equal vote", "z-norm equal",
            "gain vs best member", "oracle"]
    print("\n=== team ablation ===")
    print(ab[cols].round(4).to_string(index=False))
    print("\n=== pairwise diversity ===")
    print(dv.round(4).to_string(index=False))
    print("\n=== LaTeX body (2- and 3-branch rows) ===")
    print(latex_ablation(ab))
    print(f"\nwrote {OUT/'17_agent_ablation.csv'} and {OUT/'18_pairwise_diversity.csv'}")


if __name__ == "__main__":
    main()
