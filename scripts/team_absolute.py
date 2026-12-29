"""Absolute comparison of the heterogeneous, same-family and joint teams.

The same-family control table compares each team's gain over its own best
member, which answers "does fusion help?" but not "is the heterogeneous team
better?": every team is measured against a different reference, so a team of weak
members can show a large gain and still be less accurate. This script compares
the teams on absolute accuracy and adds two diagnostics:

  1. equal-vote rank-1 of the heterogeneous team against each same-family team as
     an absolute difference, with exact McNemar and a paired bootstrap CI;

  2. the mode diagnostic. The lighting operator brightens or darkens with equal
     probability and the occlusion operator covers the eyes or the mouth, each
     drawn per probe from the member's own seed, so a same-family team is not
     necessarily a same-failure team. Reports the share of probes on which all
     three members drew the same mode, and splits accuracy and gain by it;

  3. the joint-degradation team: the three joint runs (blur+lighting,
     blur+occlusion, lighting+occlusion) fused as one team per dataset.

    python scripts/team_absolute.py

Writes findings/21_team_absolute.csv, findings/22_mode_diagnostic.csv,
findings/23_joint_team.csv and findings/24_team_rank1_ci.csv. No GPU.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from masface import degradation, fusion, metrics  # noqa: E402

DS = {"kinect": "KinectFaceDB", "lffd": "LFFD"}
HETERO = ["agent_blur", "agent_lighting", "agent_occlusion"]
BASE_AGENT = {"blur": "agent_blur", "illumination": "agent_lighting",
              "occlusion": "agent_occlusion"}
FAMILY_LABEL = {"blur": "blur", "illumination": "lighting", "occlusion": "occlusion"}
EXTRA_SEEDS = [11, 12]
JOINT = ["joint_blur+lighting", "joint_blur+occlusion", "joint_lighting+occlusion"]
N_BOOT = 2000
SEED = 0


def load_runs(ds, names):
    out = []
    for n in names:
        p = ROOT / "results" / ds / n / "results.npz"
        if not p.exists():
            return None
        out.append(dict(np.load(p, allow_pickle=True)))
    return out


def team(ds, names):
    D = load_runs(ds, names)
    if D is None:
        return None
    labels = D[0]["probe_labels"].astype(str)
    gallery = D[0]["gallery_labels"].astype(str)
    det = [d["detected"].astype(bool) for d in D]
    ok = [metrics.correct_at_rank(d["sim"], labels, gallery, 1, dd)
          for d, dd in zip(D, det)]
    t = {"D": D, "labels": labels, "gallery": gallery, "det": det, "ok": ok,
         "sims": [d["sim"] for d in D], "quals": [d["quality"] for d in D]}
    t["best_i"] = int(np.argmax([o.mean() for o in ok]))
    return t


def fused(t, rule):
    sim, usable = fusion.STRATEGIES[rule](t["sims"], t["quals"], t["det"])
    ok = metrics.correct_at_rank(sim, t["labels"], t["gallery"], 1, usable)
    g, i = metrics.verification_scores(sim, t["labels"], t["gallery"])
    return ok, float(metrics.eer_far_frr(g, i)["eer"]), usable


def boot_ci(vectors, stat, n_boot=N_BOOT, alpha=0.05, seed=SEED):
    """Paired bootstrap over probes: every vector is resampled on the same indices."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(vectors.values())))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = stat({k: v[idx] for k, v in vectors.items()})
    return (float(np.percentile(vals, 100 * alpha / 2)),
            float(np.percentile(vals, 100 * (1 - alpha / 2))))


# --- absolute comparison ----------------------------------------------------
def absolute_comparison():
    rows = []
    for ds in DS:
        het = team(ds, HETERO)
        if het is None:
            continue
        ok_het, _, _ = fused(het, "equal vote")
        for fam, base in BASE_AGENT.items():
            names = [base] + [f"ctrl_{fam}_seed{s}" for s in EXTRA_SEEDS]
            ctrl = team(ds, names)
            if ctrl is None:
                continue
            ok_ctrl, _, _ = fused(ctrl, "equal vote")
            _, _, p = metrics.mcnemar(ok_het, ok_ctrl)
            lo, hi = metrics.bootstrap_ci_diff(ok_het, ok_ctrl, n_boot=N_BOOT, seed=SEED)
            rows.append({
                "dataset": DS[ds],
                "comparison": f"heterogeneous vs same-family {FAMILY_LABEL[fam]}",
                "heterogeneous rank-1": float(ok_het.mean()),
                "control rank-1": float(ok_ctrl.mean()),
                "difference (pp)": (ok_het.mean() - ok_ctrl.mean()) * 100,
                "CI low (pp)": lo * 100, "CI high (pp)": hi * 100,
                "McNemar p": p,
                "probes het right / ctrl wrong": int((ok_het & ~ok_ctrl).sum()),
                "probes ctrl right / het wrong": int((ok_ctrl & ~ok_het).sum()),
                "verdict": ("heterogeneous better" if p < 0.05 and lo > 0 else
                            "control better" if p < 0.05 and hi < 0 else
                            "not distinguishable")})
    return pd.DataFrame(rows)


# --- mode diagnostic --------------------------------------------------------
def member_modes(ds, family, severity, seeds, sample_ids):
    """The binary mode each member's operator drew for each probe.

    Both operators branch on a single draw from the per-probe RNG keyed by
    (sample_id, severity, seed), so the draw can be reproduced here without any
    images: lighting takes ``rng.random() < 0.5`` to invert its gamma, occlusion
    takes the same draw to choose the upper band over the lower one. The draw
    order inside each operator matters: lighting draws its gamma jitter first,
    occlusion its band height first.

    ``occlusion`` returns early without drawing the mode if the band would be
    under 2 px, which does not occur at the selected severities (0.9, 1.0) and
    image heights (256, 711).
    """
    modes = []
    for seed in seeds:
        m = np.empty(len(sample_ids), dtype=bool)
        for i, sid in enumerate(sample_ids):
            rng = degradation.make_rng(int(sid), severity, seed)
            if family == "illumination":
                rng.uniform(0.85, 1.15)        # gamma jitter, drawn first
                m[i] = rng.random() < 0.5      # True = brightened (gamma inverted)
            else:                              # occlusion
                rng.uniform(0.9, 1.1)          # band height jitter, drawn first
                m[i] = rng.random() < 0.5      # True = upper band (eyes)
        modes.append(m)
    return modes


def mode_diagnostic():
    rows = []
    for ds in DS:
        for fam in ("illumination", "occlusion"):
            base = BASE_AGENT[fam]
            names = [base] + [f"ctrl_{fam}_seed{s}" for s in EXTRA_SEEDS]
            t = team(ds, names)
            if t is None:
                continue
            meta = ROOT / "results" / ds / names[1] / "meta.json"
            import json
            severity = float(json.loads(meta.read_text())["severity"])
            seeds = [json.loads((ROOT / "results" / ds / base / "meta.json").read_text())["seed"]]
            seeds += EXTRA_SEEDS
            sample_ids = t["D"][0]["probe_ids"]

            modes = member_modes(ds, fam, severity, seeds, sample_ids)
            M = np.stack(modes)
            same_mode = (M.all(axis=0) | (~M).all(axis=0))

            ok_eq, _, _ = fused(t, "equal vote")
            ok_best = t["ok"][t["best_i"]]

            row = {"dataset": DS[ds], "team": f"same-family {FAMILY_LABEL[fam]}",
                   "modes": ("all brightened / all darkened" if fam == "illumination"
                             else "all eyes / all mouth"),
                   "probes": len(same_mode),
                   "same-mode probes": int(same_mode.sum()),
                   "same-mode share": float(same_mode.mean()),
                   "expected share if independent": 0.25}
            for tag, mask in (("same mode", same_mode), ("mixed mode", ~same_mode)):
                if mask.sum() == 0:
                    continue
                g = float(ok_eq[mask].mean() - ok_best[mask].mean())
                _, _, p = metrics.mcnemar(ok_eq[mask], ok_best[mask])
                row[f"{tag}: n"] = int(mask.sum())
                row[f"{tag}: equal vote rank-1"] = float(ok_eq[mask].mean())
                row[f"{tag}: best member rank-1"] = float(ok_best[mask].mean())
                row[f"{tag}: gain (pp)"] = g * 100
                row[f"{tag}: McNemar p"] = p
            rows.append(row)
    return pd.DataFrame(rows)


# --- joint-degradation team -------------------------------------------------
def joint_team():
    rows, members = [], []
    for ds in DS:
        t = team(ds, JOINT)
        if t is None:
            continue
        ok_eq, eer_eq, usable = fused(t, "equal vote")
        ok_zn, eer_zn, _ = fused(t, "z-norm equal")
        ok_best = t["ok"][t["best_i"]]
        lo, hi = metrics.bootstrap_ci_diff(ok_eq, ok_best, n_boot=N_BOOT, seed=SEED)
        _, _, p = metrics.mcnemar(ok_eq, ok_best)
        all_wrong = ~np.logical_or.reduce(t["ok"])
        no_face = ~np.logical_or.reduce(t["det"])

        for j, (name, o, d) in enumerate(zip(JOINT, t["ok"], t["det"])):
            members.append({"dataset": DS[ds],
                            "member": name.replace("joint_", ""),
                            "rank-1": float(o.mean()), "FTA": float((~d).mean()),
                            "is best member": j == t["best_i"]})
        rows.append({
            "dataset": DS[ds], "team": "joint-degradation (3 two-family branches)",
            "best member": JOINT[t["best_i"]].replace("joint_", ""),
            "best member rank-1": float(ok_best.mean()),
            "equal vote rank-1": float(ok_eq.mean()), "equal vote EER": eer_eq,
            "z-norm equal rank-1": float(ok_zn.mean()), "z-norm equal EER": eer_zn,
            "gain (pp)": (ok_eq.mean() - ok_best.mean()) * 100,
            "gain CI low (pp)": lo * 100, "gain CI high (pp)": hi * 100,
            "McNemar p": p,
            "oracle ceiling": float(np.logical_or.reduce(t["ok"]).mean()),
            "all three wrong": int(all_wrong.sum()),
            "  of which no face found": int((all_wrong & no_face).sum()),
            "  of which misidentified": int((all_wrong & ~no_face).sum())})

        # and against the heterogeneous team, on absolute accuracy
        het = team(ds, HETERO)
        if het is not None:
            ok_het, _, _ = fused(het, "equal vote")
            _, _, p2 = metrics.mcnemar(ok_het, ok_eq)
            lo2, hi2 = metrics.bootstrap_ci_diff(ok_het, ok_eq, n_boot=N_BOOT, seed=SEED)
            rows[-1].update({
                "vs heterogeneous: difference (pp)": (ok_het.mean() - ok_eq.mean()) * 100,
                "vs heterogeneous: CI low (pp)": lo2 * 100,
                "vs heterogeneous: CI high (pp)": hi2 * 100,
                "vs heterogeneous: McNemar p": p2})
    return pd.DataFrame(rows), pd.DataFrame(members)


def team_rank1_ci():
    """Absolute equal-vote rank-1 with a percentile bootstrap CI, for every team.

    One row per team per dataset, in the order the control figure draws them.
    The CI is on the accuracy itself, not on a difference, so it answers "how
    precisely do we know this system's rank-1" rather than "is it better".
    """
    rows = []
    specs = [("heterogeneous", HETERO)]
    specs += [(f"same-family {FAMILY_LABEL[f]}",
               [BASE_AGENT[f]] + [f"ctrl_{f}_seed{s}" for s in EXTRA_SEEDS])
              for f in BASE_AGENT]
    specs += [("joint-degradation", JOINT)]

    for ds in DS:
        for label, names in specs:
            t = team(ds, names)
            if t is None:
                continue
            ok, eer, _ = fused(t, "equal vote")
            lo, hi = boot_ci({"ok": ok}, lambda x: float(x["ok"].mean()))
            rows.append({"dataset": DS[ds], "team": label,
                         "equal vote rank-1": float(ok.mean()),
                         "CI low": lo, "CI high": hi, "equal vote EER": eer,
                         "best member rank-1": float(t["ok"][t["best_i"]].mean()),
                         "n members": len(names)})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250)

    absolute = absolute_comparison()
    (ROOT / "findings").mkdir(exist_ok=True)
    absolute.to_csv(ROOT / "findings" / "21_team_absolute.csv", index=False)
    print("--- absolute equal-vote rank-1, heterogeneous vs each control ---")
    print(absolute.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    modes = mode_diagnostic()
    modes.to_csv(ROOT / "findings" / "22_mode_diagnostic.csv", index=False)
    print("\n--- mode diagnostic ---")
    print(modes.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    jt, jm = joint_team()
    jt.to_csv(ROOT / "findings" / "23_joint_team.csv", index=False)
    jm.to_csv(ROOT / "findings" / "23_joint_team_members.csv", index=False)
    print("\n--- joint-degradation team ---")
    print(jt.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(jm.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ci = team_rank1_ci()
    ci.to_csv(ROOT / "findings" / "24_team_rank1_ci.csv", index=False)
    print("\n--- absolute equal-vote rank-1 with 95% bootstrap CI (drives fig_control) ---")
    print(ci.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nwrote findings/21_team_absolute.csv, 22_mode_diagnostic.csv, "
          "23_joint_team*.csv, 24_team_rank1_ci.csv")


if __name__ == "__main__":
    main()
