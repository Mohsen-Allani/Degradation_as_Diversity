"""Step 5 — the report figures, for all three datasets.

    python scripts_lfw/05_make_report_figures.py
    python scripts_lfw/05_make_report_figures.py --datasets kinect lffd
    python scripts_lfw/05_make_report_figures.py --pdf          # vector too

Reads only saved artefacts (results/<dataset>/*/results.npz and
artifacts/<dataset>/split.csv) and recomputes fusion in memory, so nothing under
results/kinect/ or results/lffd/ is modified. Output goes to figures/report/,
leaving the existing figures/ files untouched.

Per dataset: composition, rank-1 comparison, CMC, complementarity, strategy
landscape, quality distribution.
Across datasets: rank-1, fusion gain, detection rate.
"""

import argparse

import numpy as np
import pandas as pd

from _common import (ROOT, use, apply_style, save, BRANCHES, BRANCH_SHORT,
                     COLORS, DATASET_COLOR, DS_TITLE, DS_SHORT)

OUTDIR = ROOT / "figures" / "report"
HIGHLIGHT = ["equal vote", "quality weighted", "z-norm equal", "borda rank"]


def load_dataset(name):
    """Everything the figures need for one dataset, computed in memory."""
    config = use(name)
    from masface import fusion, metrics, results

    base, _ = results.load_agent_results("baseline")
    runs = {a: results.load_agent_results(a)[0] for a in BRANCHES}
    probe_labels = base["probe_labels"]
    labels = list(base["gallery_labels"])

    sims = [runs[a]["sim"] for a in BRANCHES]
    quals = [runs[a]["quality"] for a in BRANCHES]
    dets = [runs[a]["detected"].astype(bool) for a in BRANCHES]

    OK, CMC, R1, DET = {}, {}, {}, {}
    for nm, sim, det in [("baseline", base["sim"], base["detected"].astype(bool))] + \
                        [(a, sims[i], dets[i]) for i, a in enumerate(BRANCHES)]:
        s, c = metrics.evaluate(nm, sim, probe_labels, labels, usable=det)
        OK[nm], CMC[nm], R1[nm], DET[nm] = c["ok1"], c["cmc"], s["rank-1"], float(det.mean())

    for nm in fusion.PAPER_STRATEGIES:
        fn = fusion.STRATEGIES[nm]
        fsim, usable = fn(sims, quals, dets)
        s, c = metrics.evaluate(nm, fsim, probe_labels, labels, usable=usable)
        OK[nm], CMC[nm], R1[nm] = c["ok1"], c["cmc"], s["rank-1"]

    best_branch = max(BRANCHES, key=lambda a: R1[a])
    split_path = config.ARTIFACTS_DIR / "split.csv"
    split = pd.read_csv(split_path, dtype={"identity": str, "role": str}) \
        if split_path.exists() else None

    return {
        "name": name, "OK": OK, "CMC": CMC, "R1": R1, "DET": DET,
        "quality": {a: runs[a]["quality"] for a in BRANCHES},
        "best_branch": best_branch,
        "oracle": fusion.oracle_ceiling([OK[a] for a in BRANCHES]),
        "n_probes": int(len(probe_labels)), "n_ids": len(labels),
        "probe_labels": probe_labels, "split": split,
        "strategies": list(fusion.PAPER_STRATEGIES),
    }


# --- per dataset ------------------------------------------------------------
def fig_composition(D, plt, pdf):
    split = D["split"]
    if split is None:
        return
    probes = split[split.role == "probe"]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.0))

    per_id = probes.groupby("identity").size()
    ax[0].hist(per_id, bins=min(20, max(4, per_id.nunique())),
               color=DATASET_COLOR[D["name"]], alpha=0.85)
    ax[0].set_xlabel("probe images per identity")
    ax[0].set_ylabel("identities")
    ax[0].set_title(f"{D['n_ids']} identities, {D['n_probes']} probes")

    if probes.variation.nunique() > 1:
        counts = probes.groupby("variation").size().sort_values()
        ax[1].barh(counts.index, counts.values, color=COLORS["branch"])
        ax[1].set_xlabel("probes")
        ax[1].set_title("probes per variation")
        ax[1].tick_params(axis="y", labelsize=7)
    else:
        ax[1].axis("off")
        ax[1].text(0.02, 0.85, "protocol", fontweight="bold", transform=ax[1].transAxes)
        lines = [f"identities        {D['n_ids']}",
                 f"gallery images    {int((split.role == 'gallery').sum())}",
                 f"probe images      {D['n_probes']}",
                 f"median per person {int(per_id.median())}",
                 "enrolment         1 image per identity",
                 "protocol          closed-set identification"]
        for i, t in enumerate(lines):
            ax[1].text(0.02, 0.70 - 0.12 * i, t, family="monospace", fontsize=8,
                       transform=ax[1].transAxes)
    fig.suptitle(DS_TITLE[D["name"]], y=1.04, fontsize=11)
    save(fig, OUTDIR, f"R1_composition_{DS_SHORT[D['name']].lower()}", pdf)


def fig_rank1(D, plt, pdf):
    fusion_top = sorted(D["strategies"], key=lambda s: -D["R1"][s])[:3]
    names = ["baseline"] + BRANCHES + fusion_top
    vals = [D["R1"][n] for n in names]
    pretty = ["Clean baseline"] + [BRANCH_SHORT[b] for b in BRANCHES] + \
             [s.capitalize() for s in fusion_top]
    colors = [COLORS["baseline"]] + [COLORS["branch"]] * 3 + [COLORS["fusion"]] * len(fusion_top)

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    bars = ax.bar(pretty, vals, color=colors)
    ax.axhline(D["R1"][D["best_branch"]], color=COLORS["accent"], ls="--", lw=1,
               label=f"best single branch ({BRANCH_SHORT[D['best_branch']]})")
    ax.axhline(D["oracle"], color=COLORS["faint"], ls=":", lw=1.2, label="oracle ceiling")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}",
                ha="center", fontsize=7.5)
    ax.set_ylim(min(vals) - 0.06, max(max(vals), D["oracle"]) + 0.05)
    ax.set_ylabel("rank-1 accuracy")
    ax.set_title(f"{DS_TITLE[D['name']]} — single views against fusion")
    ax.tick_params(axis="x", labelrotation=18, labelsize=8)
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, OUTDIR, f"R2_rank1_{DS_SHORT[D['name']].lower()}", pdf)


def fig_cmc(D, plt, pdf):
    best_fusion = max(D["strategies"], key=lambda s: D["R1"][s])
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ranks = np.arange(1, len(D["CMC"]["baseline"]) + 1)
    ax.plot(ranks, D["CMC"]["baseline"], color=COLORS["baseline"], label="clean baseline")
    for i, b in enumerate(BRANCHES):
        ax.plot(ranks, D["CMC"][b], color=COLORS["branch"], alpha=0.55 + 0.15 * i,
                ls=["-", "--", ":"][i], label=BRANCH_SHORT[b])
    ax.plot(ranks, D["CMC"][best_fusion], color=COLORS["fusion"], lw=2.1,
            label=f"fusion ({best_fusion})")
    ax.set_xlabel("rank")
    ax.set_ylabel("identification rate")
    ax.set_xlim(1, min(20, ranks[-1]))
    ax.set_title(f"{DS_TITLE[D['name']]} — CMC")
    ax.legend(fontsize=7.5, loc="lower right")
    save(fig, OUTDIR, f"R3_cmc_{DS_SHORT[D['name']].lower()}", pdf)


def fig_complementarity(D, plt, pdf):
    A = np.stack([D["OK"][b] for b in BRANCHES])
    n_right = A.sum(0)
    shares = [float((n_right == k).mean()) for k in range(4)]

    fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.0))
    bars = ax[0].bar(["none", "one", "two", "all three"], shares,
                     color=[COLORS["accent"], COLORS["branch"], COLORS["branch"], COLORS["fusion"]])
    for b, v in zip(bars, shares):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", fontsize=7.5)
    ax[0].set_ylabel("share of probes")
    ax[0].set_ylim(0, max(shares) * 1.18)
    ax[0].set_title("branches that identified the probe")

    M = np.array([[float((~D["OK"][a] & ~D["OK"][b]).sum() /
                         max(1, (~D["OK"][a] | ~D["OK"][b]).sum()))
                   for b in BRANCHES] for a in BRANCHES])
    im = ax[1].imshow(M, cmap="Blues", vmin=0, vmax=1)
    ax[1].set_xticks(range(3), [BRANCH_SHORT[b] for b in BRANCHES], fontsize=8)
    ax[1].set_yticks(range(3), [BRANCH_SHORT[b] for b in BRANCHES], fontsize=8)
    for i in range(3):
        for j in range(3):
            ax[1].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                       color="white" if M[i, j] > 0.5 else "black")
    ax[1].grid(False)
    ax[1].set_title("shared failures (1.0 = identical errors)")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.suptitle(DS_TITLE[D["name"]], y=1.04, fontsize=11)
    save(fig, OUTDIR, f"R4_complementarity_{DS_SHORT[D['name']].lower()}", pdf)


def fig_strategies(D, plt, pdf):
    order = sorted(D["strategies"], key=lambda s: D["R1"][s])
    vals = [D["R1"][s] for s in order]
    colors = [COLORS["fusion"] if s in HIGHLIGHT else COLORS["branch"] for s in order]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(order, vals, color=colors)
    ax.axvline(D["R1"][D["best_branch"]], color=COLORS["accent"], ls="--", lw=1,
               label=f"best single branch ({BRANCH_SHORT[D['best_branch']]})")
    ax.axvline(D["oracle"], color=COLORS["faint"], ls=":", lw=1.2, label="oracle ceiling")
    lo = min(min(vals), D["R1"][D["best_branch"]])
    ax.set_xlim(lo - 0.05, max(max(vals), D["oracle"]) + 0.02)
    for i, v in enumerate(vals):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlabel("rank-1 accuracy")
    ax.set_title(f"{DS_TITLE[D['name']]} — ten fusion rules")
    ax.legend(fontsize=7.5, loc="lower right")
    save(fig, OUTDIR, f"R5_strategies_{DS_SHORT[D['name']].lower()}", pdf)


def fig_quality(D, plt, pdf):
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for i, b in enumerate(BRANCHES):
        q = D["quality"][b]
        q = q[q > 0]
        ax.hist(q, bins=40, histtype="step", lw=1.6, label=BRANCH_SHORT[b],
                color=["#1f5c9e", "#c0522d", "#3f8f5f"][i])
    ax.set_xlabel("calibrated quality (MagFace feature norm, mapped to [0,1])")
    ax.set_ylabel("probes")
    ax.set_title(f"{DS_TITLE[D['name']]} — quality per branch")
    ax.legend(fontsize=8)
    save(fig, OUTDIR, f"R6_quality_{DS_SHORT[D['name']].lower()}", pdf)


# --- across datasets --------------------------------------------------------
def fig_cross_rank1(Ds, plt, pdf):
    groups = ["baseline"] + BRANCHES + ["best fusion"]
    pretty = ["Clean", "Blur", "Lighting", "Occlusion", "Best fusion"]
    x = np.arange(len(groups))
    w = 0.8 / len(Ds)

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for k, D in enumerate(Ds):
        vals = [D["R1"][g] if g != "best fusion"
                else max(D["R1"][s] for s in D["strategies"]) for g in groups]
        ax.bar(x + k * w - 0.4 + w / 2, vals, width=w * 0.92,
               color=DATASET_COLOR[D["name"]], label=DS_TITLE[D["name"]])
    ax.set_xticks(x, pretty)
    ax.set_ylabel("rank-1 accuracy")
    ax.set_title("Rank-1 across the three benchmarks")
    ax.legend(fontsize=8)
    save(fig, OUTDIR, "R7_cross_rank1", pdf)


def fig_cross_gain(Ds, plt, pdf):
    rules = ["equal vote", "quality weighted", "z-norm equal", "borda rank"]
    x = np.arange(len(rules))
    w = 0.8 / len(Ds)

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for k, D in enumerate(Ds):
        base = D["R1"][D["best_branch"]]
        vals = [D["R1"][r] - base for r in rules]
        ax.bar(x + k * w - 0.4 + w / 2, vals, width=w * 0.92,
               color=DATASET_COLOR[D["name"]], label=DS_TITLE[D["name"]])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [r.capitalize() for r in rules])
    ax.set_ylabel("rank-1 gain over the best single branch")
    ax.set_title("What fusion adds, by rule and benchmark")
    ax.legend(fontsize=8)
    save(fig, OUTDIR, "R8_cross_gain", pdf)


def fig_cross_detection(Ds, plt, pdf):
    groups = ["baseline"] + BRANCHES
    pretty = ["Clean", "Blur", "Lighting", "Occlusion"]
    x = np.arange(len(groups))
    w = 0.8 / len(Ds)

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for k, D in enumerate(Ds):
        vals = [D["DET"][g] for g in groups]
        ax.bar(x + k * w - 0.4 + w / 2, vals, width=w * 0.92,
               color=DATASET_COLOR[D["name"]], label=DS_TITLE[D["name"]])
    ax.set_xticks(x, pretty)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of probes where a face was found")
    ax.set_title("Detector survival under each degradation")
    ax.legend(fontsize=8)
    save(fig, OUTDIR, "R9_cross_detection", pdf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["kinect", "lffd", "lfw_id"])
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()

    plt = apply_style()
    Ds = []
    for name in args.datasets:
        try:
            Ds.append(load_dataset(name))
            print(f"loaded {name}")
        except FileNotFoundError as e:
            print(f"skipping {name}: {e}")

    for D in Ds:
        print(f"\n{DS_TITLE[D['name']]}")
        fig_composition(D, plt, args.pdf)
        fig_rank1(D, plt, args.pdf)
        fig_cmc(D, plt, args.pdf)
        fig_complementarity(D, plt, args.pdf)
        fig_strategies(D, plt, args.pdf)
        fig_quality(D, plt, args.pdf)

    if len(Ds) > 1:
        print("\ncross-dataset")
        fig_cross_rank1(Ds, plt, args.pdf)
        fig_cross_gain(Ds, plt, args.pdf)
        fig_cross_detection(Ds, plt, args.pdf)

    print(f"\nfigures in {OUTDIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
