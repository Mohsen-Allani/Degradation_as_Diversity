"""Build every figure in one pass.

    python scripts/make_figures.py        # every figure
    python scripts/make_figures.py -v     # full traceback for skipped figures

Writes a PNG (300 dpi) and a PDF (Type-42 fonts) per figure into figures/.
Everything is recomputed from the saved score matrices in results/<dataset>/, so
no GPU, model weights or pipeline rerun are needed. Three figures read more than
that: fig2 and degradations_overview re-read the source images, and
supp_per_variation needs artifacts/<dataset>/split.csv. The README figures are
PNG only.

Figure set:

  fig1_framework           the pipeline
  fig2_degradation_strip   what each branch sees
  fig3_error_venn          rank-1 errors by cause, per branch
  fig7_gain_landscape      validation gain against the weakest severity
  fig4_det_curves          verification behaviour, branches against fusion
  fig5_severity_sweep      the severity selection on the validation split
  fig6_score_normalisation why z-norm is the effective mechanism
  results_overview         rank-1 error per branch and fusion (README)
  errors_overview          overlap of the branch errors (README)
  degradations_overview    what each branch receives (README)
  fig_control              absolute equal-vote rank-1 of the five teams
  supp_team_ablation       leave-one-out ablation
  supp_strategy_landscape  every rule at once, rank-1 against EER
  supp_per_variation       the gain per capture variation

A missing input never aborts the run: that figure is skipped with its reason and
the rest are still built, with a summary at the end.
"""

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from masface import config, degradation, fusion, metrics  # noqa: E402

FIGDIR = ROOT / "figures"
DATASETS = ["kinect", "lffd"]
AGENTS = ["agent_blur", "agent_lighting", "agent_occlusion"]

DS_TITLE = {"kinect": "KinectFaceDB", "lffd": "IST-EURECOM LFFD"}
AGENT_SHORT = {"agent_blur": "Blur", "agent_lighting": "Lighting",
               "agent_occlusion": "Occlusion"}
# Display labels. Figures say "branch" and "Clean reference", and the
# illumination family is labelled "lighting".
LABEL = {**AGENT_SHORT, "baseline (clean)": "Clean reference"}

# Okabe-Ito: colour-blind safe, and each series also carries its own dash
# pattern so nothing depends on colour surviving a greyscale print.
COLOR = {
    "agent_blur": "#0072B2", "agent_lighting": "#E69F00",
    "agent_occlusion": "#009E73",
    "equal vote": "#D55E00", "z-norm equal": "#CC79A7",
    "z-norm quality": "#CC79A7", "quality weighted": "#56B4E9",
    "median vote": "#8C8C8C", "max confidence": "#8C8C8C",
    "quality sharpened": "#56B4E9", "quality softmax": "#56B4E9",
    "borda rank": "#8C6BB1", "best quality only": "#999999",
    "baseline (clean)": "#333333",
}
DASH = {
    "agent_blur": (5, 2), "agent_lighting": (1.5, 1.5),
    "agent_occlusion": (4, 1.5, 1, 1.5),
    "equal vote": (), "z-norm equal": (3, 1.5),
    "quality weighted": (6, 2, 1, 2), "baseline (clean)": (1, 1.5),
}
# Grouping used by figure 8 and by the paper's Table 5.
FAMILY_OF = {
    "equal vote": "unweighted", "median vote": "unweighted",
    "max confidence": "unweighted",
    "quality weighted": "quality", "quality sharpened": "quality",
    "quality softmax": "quality",
    "z-norm equal": "normalised", "z-norm quality": "normalised",
    "borda rank": "rank / select", "best quality only": "rank / select",
}
FAMILY_STYLE = {
    "unweighted": ("#8C8C8C", "o"), "quality": ("#56B4E9", "s"),
    "normalised": ("#CC79A7", "D"), "rank / select": ("#8C6BB1", "^"),
}

# Threshold count for every EER computed here. This MUST match
# metrics.verification_report (n_thr=2000), otherwise the EER printed on a figure
# disagrees in the second decimal with the EER printed in the corresponding table.
N_THR = 2000

_skipped, _built = [], []


# =============================================================================
# shared helpers
# =============================================================================
def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "lines.linewidth": 1.3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42,   # Springer rejects Type 3
    })


def save(fig, name, dpi=300):
    FIGDIR.mkdir(exist_ok=True)
    fig.savefig(FIGDIR / f"{name}.png", dpi=dpi)
    fig.savefig(FIGDIR / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"    wrote figures/{name}.png and .pdf")
    _built.append(name)


def color_of(name):
    return COLOR.get(name, "#666666")


def dash_of(name):
    return DASH.get(name, ())


def load(ds):
    """Every saved system for one dataset, with the probe order asserted."""
    d = {a: np.load(ROOT / "results" / ds / a / "results.npz", allow_pickle=True)
         for a in AGENTS + ["baseline"]}
    ref = d[AGENTS[0]]["probe_ids"]
    for a in AGENTS + ["baseline"]:
        if not np.array_equal(d[a]["probe_ids"], ref):
            raise RuntimeError(f"{ds}/{a}: probe order differs from {AGENTS[0]}")
    labels = d[AGENTS[0]]["probe_labels"].astype(str)
    gallery = d[AGENTS[0]]["gallery_labels"].astype(str)
    return d, labels, gallery


def fuse(d, strategy, agents=AGENTS):
    sims = [d[a]["sim"] for a in agents]
    qual = [d[a]["quality"] for a in agents]
    det = [np.asarray(d[a]["detected"], dtype=bool) for a in agents]
    return fusion.STRATEGIES[strategy](sims, qual, det)


def correct(d, a, labels, gallery):
    return metrics.correct_at_rank(d[a]["sim"], labels, gallery, 1,
                                   np.asarray(d[a]["detected"], dtype=bool))


def det_curve(sim, labels, gallery, n_thr=N_THR):
    """FMR / FNMR sweep and the EER, on the same rule metrics.py uses."""
    gen, imp = metrics.verification_scores(sim, labels, gallery)
    lo = min(gen.min(), imp.min())
    hi = max(gen.max(), imp.max())
    thr = np.linspace(lo, hi, n_thr)
    fmr = np.array([(imp >= t).mean() for t in thr])
    fnmr = np.array([(gen < t).mean() for t in thr])
    i = int(np.argmin(np.abs(fmr - fnmr)))
    return fmr, fnmr, float((fmr[i] + fnmr[i]) / 2), len(gen), len(imp)


def znorm_stack(d):
    """Per-branch z-normalised score matrices, using masface.fusion's own rule."""
    S = np.stack([np.asarray(d[a]["sim"], dtype=float) for a in AGENTS])
    det = np.stack([np.asarray(d[a]["detected"], dtype=bool) for a in AGENTS])
    fn = getattr(fusion, "_znorm", None)
    if callable(fn):
        Z = np.asarray(fn(S, det), dtype=float)
        if Z.shape == S.shape:
            return [Z[k] for k in range(len(AGENTS))]
    M = np.where(det[:, :, None], S, np.nan)
    mu = np.nanmean(M, axis=2, keepdims=True)
    sd = np.nanstd(M, axis=2, keepdims=True)
    return [((M - mu) / np.where(sd > 1e-12, sd, 1.0))[k] for k in range(len(AGENTS))]


def split_of(ds):
    p = ROOT / "artifacts" / ds / "split.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found (run the pipeline for {ds} first)")
    return pd.read_csv(p, dtype={"identity": str, "role": str})


def resolve_image_path(recorded):
    """Best existing path for an image recorded in split.csv, or None.

    split.csv stores absolute paths taken from whichever project root built it,
    so a copied or renamed project leaves them pointing at the old tree. Rebasing
    them onto this ROOT, anchored at the 'data' folder, keeps the figures working.
    """
    direct = Path(str(recorded))
    if direct.exists():
        return direct
    parts = Path(str(recorded).replace("\\", "/")).parts
    for i, part in enumerate(parts):
        if part.lower() == "data":
            rebased = ROOT.joinpath(*parts[i:])
            return rebased if rebased.exists() else None
    return None


def control_agents(ds):
    """Same-family control runs, if ablation_samefamily.py has been run."""
    base = ROOT / "results" / ds
    found = sorted(base.glob("ctrl_*_seed*/results.npz"))
    return [p.parent.name for p in found]


# =============================================================================
# 1 -- framework
# =============================================================================
def _fbox(ax, x, y, w, h, text, *, ec="#555555", fc="white", lw=0.6, fs=6.6,
          weight="normal", ls=1.4):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.012",
                                facecolor=fc, edgecolor=ec, linewidth=lw,
                                mutation_aspect=0.5, zorder=2))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs,
            weight=weight, zorder=3, linespacing=ls)


def _arrow(ax, p0, p1, color="#555555", lw=0.6, elbow=None):
    pts = [p0] + ([(elbow, p0[1]), (elbow, p1[1])] if elbow is not None else []) + [p1]
    for a, b in zip(pts[:-1], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=1,
                solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                                 mutation_scale=6, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=1))


def fig1_framework():
    fig, ax = plt.subplots(figsize=(5.6, 3.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.045, 1)
    ax.axis("off")

    LANE_Y = {"agent_blur": 0.735, "agent_lighting": 0.500, "agent_occlusion": 0.265}
    # Box labels use the paper's vocabulary: branch, lighting.
    NAME = {"agent_blur": "Branch 1\nblur",
            "agent_lighting": "Branch 2\nlighting",
            "agent_occlusion": "Branch 3\nocclusion"}
    H = 0.190
    C = {"probe": (0.005, 0.100), "agent": (0.150, 0.315),
         "net": (0.360, 0.535), "score": (0.580, 0.715), "fuse": (0.795, 0.965)}
    W = {k: v[1] - v[0] for k, v in C.items()}

    _fbox(ax, C["probe"][0], 0.500, W["probe"], H, "Probe\nimage", fc="#f2f2f2")
    for a, y in LANE_Y.items():
        c = COLOR[a]
        _fbox(ax, C["agent"][0], y, W["agent"], H,
              NAME[a] + "\n$D_k(\\cdot\\,;s_k)$", ec=c, lw=1.0, fc=c + "14")
        _fbox(ax, C["net"][0], y, W["net"], H, "SCRFD align\n$\\rightarrow$ MagFace",
              fc="#f7f7f7")
        _fbox(ax, C["score"][0], y, W["score"], H,
              "$\\mathbf{s}_k$  cosine\n$q_k$  quality", ec=c)
        _arrow(ax, (C["probe"][1], 0.500), (C["agent"][0], y), color=c, elbow=0.126)
        _arrow(ax, (C["agent"][1], y), (C["net"][0], y), color=c)
        _arrow(ax, (C["net"][1], y), (C["score"][0], y), color=c)
        _arrow(ax, (C["score"][1], y), (C["fuse"][0], 0.500), color=c, elbow=0.755)

    _fbox(ax, C["fuse"][0], 0.545, W["fuse"], 0.330, "",
          ec=COLOR["equal vote"], lw=1.0, fc=COLOR["equal vote"] + "10")
    xf = C["fuse"][0] + W["fuse"] / 2
    ax.text(xf, 0.664, "Fusion", ha="center", va="center", fontsize=7.0,
            weight="bold", zorder=3)
    ax.text(xf, 0.487,
            r"$\hat{\mathbf{s}}=\dfrac{\sum_k w_k\tilde{\mathbf{s}}_k}{\sum_k w_k}$",
            ha="center", va="center", fontsize=7.2, zorder=3)
    _fbox(ax, C["fuse"][0] + 0.012, 0.125, W["fuse"] - 0.024, 0.140,
          "Identity\n$\\arg\\max\\,\\hat{\\mathbf{s}}$", ls=1.25)
    _arrow(ax, (xf, 0.380), (xf, 0.198), color=COLOR["equal vote"])

    _fbox(ax, C["score"][0] - 0.050, 0.938, W["score"] + 0.100, 0.110,
          "Gallery templates\nsession-1 neutral, SSPP", fc="#f2f2f2", fs=5.8, ls=1.30)
    _arrow(ax, (C["score"][0] + W["score"] / 2, 0.883),
           (C["score"][0] + W["score"] / 2, 0.836))

    ax.text((C["agent"][0] + C["agent"][1]) / 2, 0.930,
            "three independently degraded\nviews of one probe", ha="center",
            va="center", fontsize=5.8, style="italic", color="#555555",
            linespacing=1.45)
    ax.text((C["net"][0] + C["net"][1]) / 2, 0.072,
            "degradation is applied before detection:\n"
            "a face lost to a branch is that branch's failure", ha="center",
            va="center", fontsize=5.8, style="italic", color="#555555",
            linespacing=1.45)
    ax.text(0.995, -0.012,
            "$w_k$: branch weights,  $\\tilde{\\mathbf{s}}_k$: rescaled scores\n"
            "weighted rules take this form; median and maximum replace the mean",
            ha="right", va="top", fontsize=5.4, style="italic", color="#555555",
            linespacing=1.40)
    save(fig, "fig1_framework")


# =============================================================================
# 2 -- what each branch sees
# =============================================================================
def _illumination(img, s, seed, bright):
    """Illumination operator with the gamma direction forced.

    degradation.illumination picks the direction with a coin flip, so a single
    rendered sample shows only one of the two failure modes. The paper needs
    both visible, otherwise a reader sees an LFFD panel at s=1.0 that looks
    almost untouched and concludes the severity is mislabelled. The arithmetic
    below is identical to degradation.illumination; only the coin flip is
    replaced by the caller's choice.
    """
    import cv2
    rng = degradation.make_rng(seed, s, seed)
    gamma = 1.0 + 1.8 * s * rng.uniform(0.85, 1.15)
    if bright:
        gamma = 1.0 / gamma
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
    out = cv2.LUT(img, lut).astype(np.float32)
    out += rng.standard_normal(out.shape, dtype=np.float32) * (25.0 * s)
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def _degraded_views():
    """What each branch receives, for one neutral probe of each database.

    Returns one (dataset, panels, height/width) per database; a panel is
    (title, severity or None, BGR image, branch or None).
    """
    import cv2

    rows = []
    for ds in DATASETS:
        config.set_dataset(ds)
        split = split_of(ds)
        neutral = "Neutral" if ds == "kinect" else "NFF"
        probes = split[(split.role == "probe") & (split.variation == neutral)]
        if probes.empty:
            probes = split[split.role == "probe"]
        row = probes.iloc[0]
        path = resolve_image_path(row["path"])
        img = cv2.imread(str(path)) if path else None
        if img is None:
            raise FileNotFoundError(f"{ds}: cannot read {row['path']}")

        sid = int(row["sample_id"])
        sev = {a: config.AGENTS[a]["severity"] for a in AGENTS}
        # Both illumination directions, because the operator samples between them.
        panels = [
            ("Clean reference", None, img, None),
            ("Blur", sev["agent_blur"],
             degradation.agent_degrader("agent_blur")(img.copy(), sid), "agent_blur"),
            ("Lighting dark", sev["agent_lighting"],
             _illumination(img, sev["agent_lighting"], 2, bright=False), "agent_lighting"),
            ("Lighting bright", sev["agent_lighting"],
             _illumination(img, sev["agent_lighting"], 5, bright=True), "agent_lighting"),
            ("Occlusion", sev["agent_occlusion"],
             degradation.agent_degrader("agent_occlusion")(img.copy(), sid), "agent_occlusion"),
        ]
        rows.append((ds, panels, img.shape[0] / img.shape[1]))
    return rows


def fig2_degradation_strip():
    import cv2

    rows = _degraded_views()
    ncol = 5
    width = 6.4
    panel_w = width / ncol
    ratios = [r[2] for r in rows]
    title_band = 0.34
    fig = plt.figure(figsize=(width, panel_w * sum(ratios) + title_band * len(rows)))
    gs = fig.add_gridspec(len(rows), ncol, height_ratios=ratios,
                          left=0.070, right=0.99, top=0.93, bottom=0.055,
                          wspace=0.06, hspace=0.30)

    for r, (ds, panels, _) in enumerate(rows):
        for c, (title, sev, im, branch) in enumerate(panels):
            col = COLOR[branch] if branch else "#666666"
            title = title if sev is None else f"{title}  $s$={sev:.1f}"
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=6.6, pad=3.5, color=col)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.9 if c else 0.5)
                sp.set_color(col if c else "#999999")
            if c == 0:
                ax.set_ylabel(DS_TITLE[ds], fontsize=7.6, labelpad=5)

    fig.text(0.5, 0.008,
             "the lighting operator brightens or darkens with equal "
             "probability; both outcomes are shown at the same severity",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#555555")
    save(fig, "fig2_degradation_strip")


# =============================================================================
# 3 -- severity selection on validation
# =============================================================================
def fig5_severity_sweep():
    FAMILY = {"agent_blur": "blur", "agent_lighting": "illumination",
              "agent_occlusion": "occlusion"}
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.6, 2.7), sharey=True)
    axes = np.atleast_1d(axes)

    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        sweep = pd.read_csv(ROOT / "results" / ds / "stress_validation" / "sweep.csv")
        meta = json.loads((ROOT / "results" / ds / "stress_validation"
                           / "selected_agents.json").read_text())
        sel = meta["agents"]
        for agent, family in FAMILY.items():
            sub = sweep[sweep.family == family].sort_values("severity")
            ax.plot(sub["severity"], sub["rank-1 alone"], color=COLOR[agent],
                    dashes=DASH[agent], marker="o", markersize=2.2)
            s = sel[agent]["severity"]
            hit = sub[np.isclose(sub["severity"], s)]
            if not hit.empty:
                y = float(hit["rank-1 alone"].iloc[0])
                ax.plot(s, y, marker="*", markersize=10, color=COLOR[agent],
                        markeredgecolor="white", markeredgewidth=0.5, zorder=5,
                        linestyle="none")
                ax.annotate(f"{s:.2f}", xy=(s, y), xytext=(0, -11),
                            textcoords="offset points", ha="center", va="top",
                            fontsize=6.0, color=COLOR[agent])
        ax.axhline(0.90, color="#bbbbbb", lw=0.6, dashes=(2, 2), zorder=0)
        ax.set_xlabel("Severity $s$")
        ax.set_title(DS_TITLE[ds], fontsize=8.5, pad=4)
        ax.set_ylim(0, 1.08)
        ax.grid(True, lw=0.3, color="#dddddd")
        if i == 0:
            ax.text(0.02, 0.06, "harder branch $\\rightarrow$", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=6.2, style="italic",
                    color="#777777")
    axes[0].set_ylabel("Validation rank-1")

    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.34, wspace=0.10)
    handles = [Line2D([], [], color=COLOR[a], dashes=DASH[a], marker="o",
                      markersize=2.2, label=AGENT_SHORT[a]) for a in AGENTS]
    handles.append(Line2D([], [], color="#333333", marker="*", markersize=10,
                          linestyle="none", label="selected severity"))
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center",
               ncol=4, frameon=False, handlelength=2.2, columnspacing=1.5,
               bbox_to_anchor=(0.5, 0.07))
    fig.text(0.5, 0.005,
             "severity chosen on session-1 validation probes only; "
             "session-2 test probes are never used for selection",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#555555")
    save(fig, "fig5_severity_sweep")


# =============================================================================
# 4 -- DET curves
# =============================================================================
def fig4_det_curves():
    fused_shown = [s for s in ("equal vote", "quality weighted", "z-norm equal")
                   if s in fusion.STRATEGIES]
    shown = list(AGENTS) + fused_shown + ["baseline (clean)"]

    data, eer, smallest = {}, {}, np.inf
    for ds in DATASETS:
        d, labels, gallery = load(ds)
        systems = [(a, d[a]["sim"]) for a in AGENTS]
        systems += [(s, fuse(d, s)[0]) for s in fused_shown]
        systems.append(("baseline (clean)", d["baseline"]["sim"]))
        curves = []
        for name, sim in systems:
            fmr, fnmr, e, n_gen, n_imp = det_curve(sim, labels, gallery)
            curves.append((name, fmr, fnmr, e))
            eer.setdefault(name, {})[ds] = e
            smallest = min(smallest, 1.0 / max(n_gen, 1), 1.0 / max(n_imp, 1))
        data[ds] = curves
    floor = float(10 ** np.floor(np.log10(smallest)))

    key_rows = math.ceil(len(shown) / 2) + 1
    plot_h, xlab_h, note_h = 2.55, 0.42, 0.22
    key_h = 0.155 * key_rows
    total = plot_h + xlab_h + key_h + note_h
    fig = plt.figure(figsize=(6.4, total))
    gs = fig.add_gridspec(1, len(DATASETS), left=0.095, right=0.985, top=0.94,
                          bottom=(note_h + key_h + xlab_h) / total, wspace=0.20)
    axes = [fig.add_subplot(gs[0, i]) for i in range(len(DATASETS))]

    for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
        ax.plot([floor, 1], [floor, 1], color="#bbbbbb", lw=0.5, zorder=0)
        for name, fmr, fnmr, e in data[ds]:
            z = 4 if name not in AGENTS else 3
            ax.plot(np.maximum(fmr, floor), np.maximum(fnmr, floor),
                    color=color_of(name), dashes=dash_of(name), zorder=z)
            ax.plot([max(e, floor)], [max(e, floor)], marker="o", markersize=2.6,
                    color=color_of(name), markeredgecolor="white",
                    markeredgewidth=0.4, zorder=z + 1, linestyle="none")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(floor, 1); ax.set_ylim(floor, 1)
        ax.set_xlabel("False accept rate")
        ax.set_title(DS_TITLE[ds], fontsize=8.5, pad=4)
        ax.grid(True, which="major", lw=0.3, color="#dddddd")
        if i == 0:
            ax.set_ylabel("False reject rate")
            ax.annotate("better", xy=(floor * 3, floor * 3), xytext=(30, 22),
                        textcoords="offset points", fontsize=6.2, style="italic",
                        color="#888888",
                        arrowprops=dict(arrowstyle="->", lw=0.6, color="#888888"))

    # Legend that also carries the EER numbers, in its own band under the axes.
    axk = fig.add_axes((0.06, note_h / total, 0.92, key_h / total))
    axk.set_xlim(0, 1); axk.set_ylim(0, 1); axk.axis("off")
    per = math.ceil(len(shown) / 2)
    dy = 1.0 / max(per + 1, 1)
    for b in range(2):
        x0, y = b * 0.5, 1.0 - dy / 2
        axk.text(x0 + 0.5 * 0.115, y, "EER (%)", ha="left", va="center",
                 fontsize=6.2, style="italic", color="#555555")
        for j, h in enumerate(("Kinect", "LFFD")):
            axk.text(x0 + 0.5 * (0.66 + 0.17 * j), y, h, ha="right", va="center",
                     fontsize=6.2, style="italic", color="#555555")
        y -= dy
        for name in shown[b * per:(b + 1) * per]:
            axk.plot([x0 + 0.5 * 0.02, x0 + 0.5 * 0.095], [y, y],
                     color=color_of(name), dashes=dash_of(name), lw=1.3,
                     solid_capstyle="butt", clip_on=False)
            axk.text(x0 + 0.5 * 0.115, y, LABEL.get(name, name), ha="left",
                     va="center", fontsize=6.8)
            for j, ds in enumerate(DATASETS):
                axk.text(x0 + 0.5 * (0.66 + 0.17 * j), y, f"{eer[name][ds] * 100:.2f}",
                         ha="right", va="center", fontsize=6.8)
            y -= dy

    fig.text(0.5, 0.004,
             "grey diagonal: FAR = FRR;  dot: each system's equal-error point",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#666666")
    save(fig, "fig4_det_curves")


# =============================================================================
# 5 -- error complementarity (Venn)
# =============================================================================
def _venn_counts(err):
    a, b, c = err
    return {"A": int((a & ~b & ~c).sum()), "B": int((~a & b & ~c).sum()),
            "C": int((~a & ~b & c).sum()), "AB": int((a & b & ~c).sum()),
            "AC": int((a & ~b & c).sum()), "BC": int((~a & b & c).sum()),
            "ABC": int((a & b & c).sum())}


def fig3_error_venn():
    """Three-set Venn of branch errors, split by what kind of error it was.

    One column per error category and one row per dataset. The split matters to
    the argument: a probe no branch could detect is unrecoverable by any fusion
    rule, while a probe that two branches misidentify and the third gets right is
    exactly what fusion exists to rescue. Pooling the two hides that difference
    behind a single centre count.
    """
    R = 0.62
    CENTRES = {"A": (-0.32, 0.20), "B": (0.32, 0.20), "C": (0.0, -0.34)}
    LABELPOS = {"A": (-0.68, 0.44), "B": (0.68, 0.44), "C": (0.0, -0.78),
                "AB": (0.0, 0.50), "AC": (-0.43, -0.27), "BC": (0.43, -0.27),
                "ABC": (0.0, 0.06)}
    SETPOS = {"A": (-0.80, 0.92), "B": (0.80, 0.92), "C": (0.0, -1.12)}
    CATEGORIES = [
        ("all errors", "every probe the branch got wrong, for any reason"),
        ("no face detected", "the degradation hid the face from the detector"),
        ("wrong identity", "a face was found and the wrong person named"),
    ]

    fig, axes = plt.subplots(len(DATASETS), len(CATEGORIES), figsize=(6.4, 4.9))
    axes = np.atleast_2d(axes)

    for r, ds in enumerate(DATASETS):
        d, labels, gallery = load(ds)
        n = len(labels)
        ok = {a: correct(d, a, labels, gallery) for a in AGENTS}
        det = {a: d[a]["detected"].astype(bool) for a in AGENTS}
        sets = {
            "all errors":      [~ok[a] for a in AGENTS],
            "no face detected": [~det[a] for a in AGENTS],
            # A misidentification only: a face was found, and it was named wrong.
            "wrong identity":  [(~ok[a]) & det[a] for a in AGENTS],
        }
        for c, (cat, _) in enumerate(CATEGORIES):
            ax = axes[r, c]
            err = sets[cat]
            cnt = _venn_counts(err)
            shared = cnt["ABC"]
            for key, a in zip("ABC", AGENTS):
                ax.add_patch(Circle(CENTRES[key], R, facecolor=COLOR[a], alpha=0.30,
                                    edgecolor=COLOR[a], linewidth=0.9))
                ax.text(*SETPOS[key], AGENT_SHORT[a], ha="center", va="center",
                        fontsize=6.6, color=COLOR[a], weight="bold")
            for region, pos in LABELPOS.items():
                v = cnt[region]
                bold = region == "ABC"
                ax.text(*pos, str(v), ha="center", va="center",
                        fontsize=8.0 if bold else 7.0,
                        weight="bold" if bold else "normal",
                        color="#111111" if bold else ("#333333" if v else "#777777"))
            total = int(np.logical_or.reduce(err).sum())
            ax.text(0, -1.46, f"any branch: {total}   all three: {shared}",
                    ha="center", va="center", fontsize=6.4, color="#333333")
            if c == 0:
                oracle = 1.0 - cnt["ABC"] / n
                ax.text(0, -1.63, f"oracle ceiling {oracle:.4f}", ha="center",
                        va="center", fontsize=6.4, color="#333333")
            if r == 0:
                ax.set_title(cat, fontsize=8.0, pad=4)
            if c == 0:
                ax.text(-1.34, 0.0, f"{DS_TITLE[ds]}\n($N$={n})", rotation=90,
                        ha="center", va="center", fontsize=7.6)
            ax.set_xlim(-1.30, 1.30); ax.set_ylim(-1.76, 1.20)
            ax.set_aspect("equal"); ax.axis("off")
            print(f"    [{ds}] {cat}: any {total}, all three {shared}")

    fig.subplots_adjust(left=0.035, right=0.995, top=0.945, bottom=0.055,
                        wspace=0.02, hspace=0.07)
    fig.text(0.5, 0.012,
             "each region counts probes; the bold centre counts the probes on which "
             "all three branches fail",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#555555")
    save(fig, "fig3_error_venn")


# =============================================================================
# 6 -- team ablation: does every branch contribute?
# =============================================================================
def _team_row(d, labels, gallery, agents, ok_all):
    best = max(float(ok_all[a].mean()) for a in agents)
    oracle = float(np.stack([ok_all[a] for a in agents]).any(axis=0).mean())
    if len(agents) == 1:
        return best, best, oracle
    sim, usable = fuse(d, "equal vote", agents)
    hit = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
    return best, float(hit.mean()), oracle


def supp_team_ablation():
    import itertools

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.4, 3.0))
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, DATASETS):
        d, labels, gallery = load(ds)
        ok_all = {a: correct(d, a, labels, gallery) for a in AGENTS}

        rows = []
        for a in AGENTS:
            b, f, o = _team_row(d, labels, gallery, [a], ok_all)
            rows.append((AGENT_SHORT[a] + " alone", b, f, o, "single"))
        for pair in itertools.combinations(AGENTS, 2):
            b, f, o = _team_row(d, labels, gallery, list(pair), ok_all)
            rows.append((" + ".join(AGENT_SHORT[a][:5] for a in pair), b, f, o, "pair"))
        b, f, o = _team_row(d, labels, gallery, AGENTS, ok_all)
        rows.append(("all three", b, f, o, "full"))

        # Same-family control, if it has been run.
        ctrl = control_agents(ds)
        if len(ctrl) >= 2:
            team = [AGENTS[0]] + ctrl[:2]
            dd = dict(d)
            for c in ctrl[:2]:
                dd[c] = np.load(ROOT / "results" / ds / c / "results.npz",
                                allow_pickle=True)
            ok_c = {a: metrics.correct_at_rank(
                dd[a]["sim"], labels, gallery, 1,
                np.asarray(dd[a]["detected"], dtype=bool)) for a in team}
            b, f, o = _team_row(dd, labels, gallery, team, ok_c)
            rows.append(("same family $\\times$3", b, f, o, "control"))

        y = np.arange(len(rows))[::-1]
        lo = min(min(r[1] for r in rows), min(r[2] for r in rows)) - 0.012
        span = 1.0 - lo
        xmax = 1.0 + span * 0.155          # reserved band for the gain column
        agent_col = {AGENT_SHORT[a] + " alone": COLOR[a] for a in AGENTS}
        for yi, (name, best, fused, oracle, kind) in zip(y, rows):
            col = {"single": agent_col.get(name, "#aaaaaa"), "pair": "#7f7f7f",
                   "full": COLOR["equal vote"], "control": "#8C6BB1"}[kind]
            if kind != "single":
                ax.plot([best, oracle], [yi, yi], color="#dddddd", lw=3.0,
                        solid_capstyle="butt", zorder=1)
                ax.plot([best], [yi], marker="|", markersize=7, color="#666666",
                        markeredgewidth=1.1, zorder=3, linestyle="none")
                ax.plot([oracle], [yi], marker="D", markersize=3.4,
                        markerfacecolor="white", markeredgecolor="#666666",
                        markeredgewidth=0.7, zorder=3, linestyle="none")
                ax.text(1.0 + span * 0.02, yi, f"{(fused - best) * 100:+.2f}",
                        ha="left", va="center", fontsize=6.4, color=col)
            ax.plot([fused], [yi], marker="o", markersize=5.0, color=col,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=4,
                    linestyle="none")
        ax.axvline(1.0, color="#cccccc", lw=0.6, zorder=0)

        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
        ax.set_xlim(lo, xmax)
        ax.set_xticks([t for t in ax.get_xticks() if lo <= t <= 1.0])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel("Rank-1")
        ax.set_title(DS_TITLE[ds], fontsize=8.5, pad=4)
        ax.grid(axis="x", lw=0.3, color="#dddddd")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    handles = [
        Line2D([], [], marker="|", markersize=7, color="#666666", linestyle="none",
               markeredgewidth=1.1, label="best member"),
        Line2D([], [], marker="o", markersize=5, color=COLOR["equal vote"],
               linestyle="none", label="equal-vote fusion"),
        Line2D([], [], marker="D", markersize=3.4, markerfacecolor="white",
               markeredgecolor="#666666", linestyle="none", label="oracle ceiling"),
    ]
    fig.subplots_adjust(left=0.155, right=0.985, top=0.90, bottom=0.29, wspace=0.42)
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center",
               ncol=3, frameon=False, columnspacing=2.0, bbox_to_anchor=(0.5, 0.075))
    fig.text(0.5, 0.008,
             "right-hand number: gain over the best member of that team, "
             "in percentage points",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#555555")
    save(fig, "supp_team_ablation")


# =============================================================================
# 7 -- what normalisation does to the scores
# =============================================================================
def fig6_score_normalisation():
    COL_TITLE = ["Raw cosine scores", "After $z$-normalisation"]
    fig, axes = plt.subplots(len(DATASETS), 2, figsize=(5.8, 4.2), sharex="col")
    axes = np.atleast_2d(axes)

    for r, ds in enumerate(DATASETS):
        d, labels, gallery = load(ds)
        zed = znorm_stack(d)
        for c in range(2):
            ax = axes[r, c]
            for k, a in enumerate(AGENTS):
                if c == 1:
                    sim = zed[k]
                else:
                    sim = np.asarray(d[a]["sim"], dtype=float).copy()
                    sim[~np.asarray(d[a]["detected"], dtype=bool)] = np.nan
                gen, imp = metrics.verification_scores(sim, labels, gallery)
                gen, imp = gen[np.isfinite(gen)], imp[np.isfinite(imp)]
                ax.hist(imp, bins=70, density=True, histtype="stepfilled",
                        color=COLOR[a], alpha=0.16, linewidth=0, zorder=2)
                ax.hist(gen, bins=35, density=True, histtype="step",
                        color=COLOR[a], linewidth=1.1, zorder=3)
                ax.axvline(imp.mean(), color=COLOR[a], lw=0.7, dashes=(2, 2),
                           alpha=0.9, zorder=4)
            ax.grid(True, lw=0.3, color="#dddddd", zorder=0)
            if r == 0:
                ax.set_title(COL_TITLE[c], fontsize=8.5, pad=5)
            if c == 0:
                ax.set_ylabel(f"{DS_TITLE[ds]}\ndensity", fontsize=7.6)
            if r == len(DATASETS) - 1:
                ax.set_xlabel("Cosine similarity" if c == 0
                              else "Normalised score ($\\sigma$ units)")

    handles = [Line2D([], [], color=COLOR[a], lw=1.1, label=AGENT_SHORT[a])
               for a in AGENTS]
    handles += [Line2D([], [], color="#333333", lw=1.1, label="genuine (outline)"),
                Line2D([], [], color="#333333", lw=6, alpha=0.16,
                       label="impostor (filled)"),
                Line2D([], [], color="#333333", lw=0.7, dashes=(2, 2),
                       label="impostor mean")]
    fig.subplots_adjust(left=0.115, right=0.985, top=0.92, bottom=0.215,
                        wspace=0.20, hspace=0.30)
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center",
               ncol=3, frameon=False, handlelength=2.0, columnspacing=1.6,
               bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.008,
             "left: the impostor means sit apart, so an unnormalised sum is "
             "dominated by one branch;  right: aligned",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#666666")
    save(fig, "fig6_score_normalisation")


# =============================================================================
# 8 -- all ten rules at once
# =============================================================================
def supp_strategy_landscape():
    """Every fusion rule at once, grouped by family, in a fixed shared order.

    A rank-1 against EER scatter was the obvious encoding and the wrong one: on
    KinectFaceDB seven rules sit at exactly 0.9850, so their labels land on top
    of each other and the figure becomes unreadable. The lollipop keeps one row
    per rule in the same order in both panels, so a reader can compare the two
    databases row by row, and rank-1 moves to its own column where it cannot
    collide with anything.
    """
    order = [s for s in FAMILY_OF if s in fusion.STRATEGIES]
    # y positions with a gap between families
    ypos, gaps, prev = {}, 0, None
    for i, s in enumerate(order):
        fam = FAMILY_OF[s]
        if prev is not None and fam != prev:
            gaps += 0.6
        ypos[s] = -(i + gaps)
        prev = fam

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.4, 3.1), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, DATASETS):
        d, labels, gallery = load(ds)
        vals = {}
        for s in order:
            sim, usable = fuse(d, s)
            hit = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
            _, _, e, _, _ = det_curve(sim, labels, gallery)
            vals[s] = (float(hit.mean()), e * 100)

        ref = vals["equal vote"][1] if "equal vote" in vals else None
        xmax = max(v[1] for v in vals.values())
        band = xmax * 1.62                       # room for the rank-1 column
        if ref is not None:
            ax.axvline(ref, color="#bbbbbb", lw=0.7, dashes=(3, 2), zorder=1)

        for s in order:
            r1, e = vals[s]
            col, mk = FAMILY_STYLE[FAMILY_OF[s]]
            y = ypos[s]
            ax.plot([0, e], [y, y], color=col, lw=1.0, alpha=0.45, zorder=2)
            ax.plot([e], [y], marker=mk, markersize=4.6, color=col,
                    markeredgecolor="white", markeredgewidth=0.5, linestyle="none",
                    zorder=4)
            ax.text(xmax * 1.24, y, f"{e:.2f}", ha="right", va="center", fontsize=6.3,
                    color="#333333")
            ax.text(band, y, f"{r1:.4f}", ha="right", va="center", fontsize=6.3,
                    color="#333333")

        top = max(ypos.values()) + 1.0
        ax.text(xmax * 1.24, top, "EER", ha="right", va="center", fontsize=6.2,
                style="italic", color="#555555")
        ax.text(band, top, "rank-1", ha="right", va="center", fontsize=6.2,
                style="italic", color="#555555")
        ax.set_xlim(0, band * 1.02)
        ax.set_ylim(min(ypos.values()) - 0.8, top + 0.6)
        ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= xmax * 1.02])
        ax.set_xlabel("EER (%)")
        ax.set_title(DS_TITLE[ds], fontsize=8.5, pad=4)
        ax.grid(axis="x", lw=0.3, color="#dddddd")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks([ypos[s] for s in order])
    axes[0].set_yticklabels(order, fontsize=6.8)

    handles = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=4.6,
                      label=f) for f, (c, m) in FAMILY_STYLE.items()]
    handles.append(Line2D([], [], color="#bbbbbb", lw=0.7, dashes=(3, 2),
                          label="equal-vote EER"))
    fig.subplots_adjust(left=0.185, right=0.985, top=0.90, bottom=0.29, wspace=0.10)
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center",
               ncol=5, frameon=False, columnspacing=1.5, handlelength=1.8,
               bbox_to_anchor=(0.5, 0.055))
    fig.text(0.5, 0.008,
             "shorter is better; the normalised family is the only one that "
             "improves on the equal vote on both databases",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#555555")
    save(fig, "supp_strategy_landscape")


# =============================================================================
# 9 -- which captures the gain comes from
# =============================================================================
def supp_per_variation():
    BEST_C, FUSE_C = "#E69F00", COLOR["equal vote"]
    panels = []
    for ds in DATASETS:
        d, labels, gallery = load(ds)
        split = split_of(ds).set_index("sample_id")
        ids = d[AGENTS[0]]["probe_ids"]
        if "variation" not in split.columns:
            raise KeyError(f"artifacts/{ds}/split.csv has no 'variation' column")
        var = split.loc[ids, "variation"].astype(str).to_numpy()

        ok = {a: correct(d, a, labels, gallery) for a in AGENTS}
        best_a = max(AGENTS, key=lambda a: ok[a].mean())
        sim, usable = fuse(d, "equal vote")
        fused = metrics.correct_at_rank(sim, labels, gallery, 1, usable)

        rows = [{"v": v, "best": ok[best_a][var == v].mean() * 100,
                 "fused": fused[var == v].mean() * 100, "n": int((var == v).sum())}
                for v in np.unique(var)]
        panels.append((ds, pd.DataFrame(rows).sort_values("best"), best_a))

    widths = [max(len(p[1]), 1) for p in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4, 2.6),
                             gridspec_kw={"width_ratios": widths})
    axes = np.atleast_1d(axes)
    for ax, (ds, df, best_a) in zip(axes, panels):
        x = np.arange(len(df))
        w = 0.40
        ax.bar(x - w / 2, df.best, w, color=BEST_C, label="best single branch")
        ax.bar(x + w / 2, df.fused, w, color=FUSE_C, label="equal-vote fusion")
        for xi, (b, f) in enumerate(zip(df.best, df.fused)):
            if f - b >= 1.0:
                ax.text(xi, max(b, f) + 1.5, f"+{f - b:.0f}", ha="center",
                        fontsize=5.8, color=FUSE_C)
        ax.set_xticks(x)
        ax.set_xticklabels(df.v, rotation=70, ha="right", fontsize=5.8)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(f"{DS_TITLE[ds]}  (best branch: {AGENT_SHORT[best_a].lower()})",
                     fontsize=8.0, pad=4)
        ax.grid(axis="y", lw=0.3, color="#dddddd")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Rank-1 (%)")
    for ax in axes[1:]:
        ax.set_yticklabels([])

    handles, labs = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.30, wspace=0.06)
    fig.legend(handles, labs, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.02))
    save(fig, "supp_per_variation")


# =============================================================================
# 7 -- validation gain landscape
# =============================================================================
def _teams_table(ds):
    """The validation severity sweep for one dataset, with derived columns."""
    import ast
    path = ROOT / "results" / ds / "stress_validation" / "teams.csv"
    t = pd.read_csv(path)
    t["members"] = t["members"].apply(ast.literal_eval)
    t["weakest severity"] = t["members"].apply(lambda m: min(sev for _, sev in m))
    t["equal vote gain"] = t["equal vote"] - t["best agent"]
    t["quality weighted gain"] = t["quality weighted"] - t["best agent"]
    return t


def fig7_gain_landscape():
    """Collaborative gain against the weakest severity in the assignment.

    Every admissible severity assignment from the validation sweep is one point,
    placed at the weakest severity any of its three branches runs at. The point
    is the equal-vote gain; the two lines are the medians of the equal-vote and
    quality-weighted gains at each weakest-severity value. The star is the
    assignment that was selected and carried to the test set.

    The reading the paper takes from it: gain is not bought by making every
    branch hard. It appears once the weakest branch is degraded enough to fail
    differently from the others, and the two rules track each other throughout --
    quality weighting does not add a mechanism beyond averaging.
    """
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.4, 2.85), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, DATASETS):
        config.set_dataset(ds)
        t = _teams_table(ds)
        jitter = np.random.default_rng(0).uniform(-0.012, 0.012, len(t))

        ax.axhline(0, color="#999999", lw=0.7, zorder=1)
        ax.scatter(t["weakest severity"] + jitter, t["equal vote gain"] * 100,
                   s=5.5, color=COLOR["equal vote"], alpha=0.30,
                   edgecolors="none", zorder=2, label="equal vote, one assignment")

        for rule, col, dash in (("equal vote gain", COLOR["equal vote"], ()),
                                ("quality weighted gain", COLOR["quality weighted"],
                                 (5, 1.8))):
            med = t.groupby("weakest severity")[rule].median()
            ax.plot(med.index, med.to_numpy() * 100, color=col, lw=1.4, dashes=dash,
                    marker="o", markersize=2.6, zorder=3,
                    label=f"median, {rule.replace(' gain', '')}")

        star = t.iloc[0]
        ax.plot([star["weakest severity"]], [star["equal vote gain"] * 100],
                marker="*", markersize=13, color="#D55E00", markeredgecolor="white",
                markeredgewidth=0.6, linestyle="none", zorder=5,
                label="selected assignment")

        n_at = int((t["weakest severity"] >= 0.7).sum())
        n_gain = int(((t["weakest severity"] >= 0.7)
                      & (t["quality weighted gain"] > 0)).sum())
        ax.set_title(f"{DS_TITLE[ds]}  ({len(t)} admissible assignments)",
                     fontsize=8.2, pad=4)
        ax.set_xlabel("weakest severity in the assignment")
        ax.text(0.03, 0.955, rf"weakest $\geq$ 0.7: {n_gain} of {n_at} gain",
                transform=ax.transAxes, fontsize=6.4, va="top", color="#555555")
        ax.grid(True, axis="y", lw=0.3, color="#e6e6e6")
        print(f"    [{ds}] {len(t)} assignments, "
              f"{int((t['quality weighted gain'] >= 0).sum())} with non-negative gain; "
              f"weakest>=0.7: {n_gain}/{n_at} gaining; "
              f"selected weakest {star['weakest severity']:.1f}")

    axes[0].set_ylabel("collaborative gain (rank-1, pp)")
    # Legend in its own band under the axes: inside either panel it would sit on
    # top of the scatter it is explaining.
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, frameon=False, fontsize=6.4, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, 0.085), handlelength=1.8,
               columnspacing=1.6, handletextpad=0.5)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.30, wspace=0.07)
    fig.text(0.5, 0.012,
             "one point per admissible severity assignment on the session-1 validation "
             "split;  star: the assignment carried to the test set",
             ha="center", va="bottom", fontsize=6.2, style="italic", color="#555555")
    save(fig, "fig7_gain_landscape")


# =============================================================================
# control -- same-family teams against the heterogeneous team
# =============================================================================
# The README figures share the look of pipeline_overview.png.
PAGE_INK, PAGE_BAND, PAGE_FUSION = "#141a26", "#eef2f8", "#1f2a44"
PAGE_COLOR = {"agent_blur": "#2a7fe0", "agent_lighting": "#f07230",
              "agent_occlusion": "#00b894"}
PAGE_FONT = {"font.family": "sans-serif",
             "font.sans-serif": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"]}


def save_page(fig, name):
    """PNG only: these figures are for the README, not for the paper."""
    FIGDIR.mkdir(exist_ok=True)
    fig.savefig(FIGDIR / f"{name}.png", dpi=170, pad_inches=0.18)
    plt.close(fig)
    print(f"    wrote figures/{name}.png")
    _built.append(name)


def results_overview():
    """Rank-1 error rate of each branch and of the equal vote."""
    ink, band = PAGE_INK, PAGE_BAND
    with plt.rc_context(PAGE_FONT):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.7))
        fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.17, wspace=0.24)
        for ax, ds in zip(axes, DATASETS):
            d, labels, gallery = load(ds)
            ok = {a: correct(d, a, labels, gallery) for a in AGENTS}
            sim, usable = fuse(d, "equal vote")
            fused = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
            best = max(AGENTS, key=lambda a: ok[a].mean())
            p = metrics.mcnemar(ok[best], fused)[2]
            all_fail = float((~np.stack(list(ok.values()))).all(axis=0).mean()) * 100

            ax.axhspan(2.55, 3.45, color=band, zorder=0, lw=0)
            for y, a in enumerate(AGENTS):
                e = (1 - ok[a].mean()) * 100
                ax.barh(y, e, height=0.36, color=PAGE_COLOR[a], zorder=3)
                ax.text(e + 0.25, y, f"{e:.1f}%", va="center", fontsize=15, color=ink,
                        bbox=dict(fc="white", ec="none", pad=1.5), zorder=2)
                if a == best:
                    ax.text(e + 2.15, y, "best single branch", va="center", fontsize=12.5,
                            style="italic", color=ink,
                            bbox=dict(fc="white", ec="none", pad=1.5), zorder=2)
            e, e_best = (1 - fused.mean()) * 100, (1 - ok[best].mean()) * 100
            ax.barh(3, e, height=0.36, color=PAGE_FUSION, zorder=3)
            ax.text(e + 0.35, 3, f"{e:.1f}%", va="center", fontsize=15, weight="bold", color=ink)
            ax.text(e + 2.6, 3, f"{e_best - e:.1f} points less than the best branch",
                    va="center", fontsize=12.5, color=ink)
            ax.plot([all_fail] * 2, [2.6, 3.62], color=ink, lw=1.4, ls=(0, (4, 3)), zorder=4)
            ax.text(all_fail + 0.12, 3.70, f"all three branches fail: {all_fail:.1f}%",
                    va="center", fontsize=12, color=ink)

            ax.set_yticks(range(4), [AGENT_SHORT[a] for a in AGENTS] + ["Fusion"], fontsize=15)
            ax.get_yticklabels()[-1].set_weight("bold")
            ax.set_ylim(3.95, -0.5)
            ax.set_xlim(0, 16.5)
            ax.set_xticks([0, 5, 10, 15], ["0%", "5%", "10%", "15%"], fontsize=12)
            ax.tick_params(length=0, colors=ink)
            ax.grid(True, axis="x", color="#e3e7ee", lw=1.0, zorder=0)
            ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_visible(False)
            mantissa, exp = f"{p:.1e}".split("e")
            ax.set_xlabel(f"Rank-1 error rate      exact McNemar p = "
                          f"{mantissa}$\\times$10$^{{{int(exp)}}}$",
                          fontsize=12.5, color=ink, labelpad=8)
            ax.set_title(f"{DS_TITLE[ds]}", loc="left", fontsize=19, weight="bold",
                         color=ink, pad=14)
            ax.text(1.0, 1.045, f"{len(labels):,} test probes", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=12.5, color=ink)
        save_page(fig, "results_overview")


def errors_overview():
    """How the rank-1 errors of the three branches overlap.

    The README version of fig3_error_venn: all errors in the circles, the split
    between missed faces and wrong identities in the text below them.
    """
    centres = {"A": (-0.34, 0.20), "B": (0.34, 0.20), "C": (0.0, -0.37)}
    numbers = {"A": (-0.66, 0.36), "B": (0.66, 0.36), "C": (0.0, -0.76),
               "AB": (0.0, 0.50), "AC": (-0.43, -0.22), "BC": (0.43, -0.22),
               "ABC": (0.0, 0.03)}
    names = {"A": (-0.82, 0.80, "right"), "B": (0.82, 0.80, "left"),
             "C": (0.62, -0.80, "left")}
    with plt.rc_context(PAGE_FONT):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.6))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.0, wspace=0.04)
        for ax, ds in zip(axes, DATASETS):
            d, labels, gallery = load(ds)
            wrong = [~correct(d, a, labels, gallery) for a in AGENTS]
            missed = [~d[a]["detected"].astype(bool) for a in AGENTS]
            count, n = _venn_counts(wrong), len(labels)
            for key, a in zip("ABC", AGENTS):
                ax.add_patch(Circle(centres[key], 0.64, facecolor=PAGE_COLOR[a],
                                    alpha=0.24, lw=0, zorder=1))
                ax.add_patch(Circle(centres[key], 0.64, facecolor="none",
                                    edgecolor=PAGE_COLOR[a], lw=2.6, zorder=2))
                x, y, ha = names[key]
                ax.text(x, y, AGENT_SHORT[a], ha=ha, va="center", fontsize=16,
                        weight="bold", color=PAGE_INK)
            for region, (x, y) in numbers.items():
                centre = region == "ABC"
                ax.text(x, y, str(count[region]), ha="center", va="center",
                        fontsize=25 if centre else 17, color=PAGE_INK,
                        weight="bold" if centre else "normal")

            some = np.logical_or.reduce(wrong)
            lost = np.logical_or.reduce(missed)
            named = np.logical_or.reduce([w & ~m for w, m in zip(wrong, missed)])
            ax.text(0, -1.25, f"All three fail on {count['ABC']} of {n:,} probes "
                    f"({count['ABC'] / n:.1%})", ha="center", va="center",
                    fontsize=15, weight="bold", color=PAGE_INK)
            ax.text(0, -1.52, f"At least one fails on {some.sum()}: a missed face on "
                    f"{lost.sum()},\na wrong identity on {named.sum()}, both on "
                    f"{(lost & named).sum()}", ha="center", va="center",
                    fontsize=12.5, linespacing=1.45, color=PAGE_INK)
            ax.set_title(DS_TITLE[ds], fontsize=19, weight="bold", color=PAGE_INK, pad=12)
            ax.set_xlim(-1.62, 1.62); ax.set_ylim(-1.68, 0.92)
            ax.set_aspect("equal"); ax.axis("off")
        save_page(fig, "errors_overview")


def degradations_overview(rows=None):
    """What each branch receives: the README version of fig2_degradation_strip."""
    import cv2

    rows = rows or _degraded_views()
    width, side, gap = 11.0, 0.05, 0.16
    w = (width - 2 * side - 4 * gap) / 5
    title, caption, between = 0.46, 0.62, 0.22
    heights = [w * ratio for _, _, ratio in rows]
    height = sum(heights) + len(rows) * (title + caption) + (len(rows) - 1) * between
    with plt.rc_context(PAGE_FONT):
        fig = plt.figure(figsize=(width, height))
        top = height
        for (ds, panels, _), h in zip(rows, heights):
            fig.text(side / width, (top - 0.16) / height, DS_TITLE[ds], fontsize=19,
                     weight="bold", color=PAGE_INK, va="center")
            bottom = top - title - h
            for c, (name, sev, im, branch) in enumerate(panels):
                x = side + c * (w + gap)
                ax = fig.add_axes([x / width, bottom / height, w / width, h / height])
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), aspect="auto",
                          interpolation="lanczos")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(4.0 if branch else 1.4)
                    sp.set_color(PAGE_COLOR[branch] if branch else PAGE_INK)
                centre = (x + w / 2) / width
                fig.text(centre, (bottom - 0.20) / height, name.replace(" ", ", ", 1)
                         if branch else name, fontsize=14.5, weight="bold",
                         color=PAGE_INK, ha="center", va="center")
                fig.text(centre, (bottom - 0.44) / height, "no degradation"
                         if sev is None else f"severity {sev:.1f}", fontsize=12.5,
                         color=PAGE_INK, ha="center", va="center")
            top = bottom - caption - between
        save_page(fig, "degradations_overview")


def fig_control():
    """Absolute equal-vote rank-1 per team, with 95% bootstrap CIs.

    Five teams per dataset: the heterogeneous team the paper proposes, the three
    same-family controls, and the joint-degradation team. Plotted on absolute
    accuracy rather than gain over each team's own best member, because the gain
    is measured against a different baseline for every team and a team of weak
    members can post a large gain while being the less accurate system.

    Sized for half an LNCS text width (122 mm), so it can sit beside a paragraph.
    Reads findings/24_team_rank1_ci.csv, written by scripts/team_absolute.py.
    """
    df = pd.read_csv(ROOT / "findings" / "24_team_rank1_ci.csv")

    order = ["heterogeneous", "same-family blur", "same-family lighting",
             "same-family occlusion", "joint-degradation"]
    short = {"heterogeneous": "hetero.", "same-family blur": "blur$\\times$3",
             "same-family lighting": "light$\\times$3",
             "same-family occlusion": "occl$\\times$3",
             "joint-degradation": "joint"}
    cols = {"heterogeneous": "#D55E00", "same-family blur": COLOR["agent_blur"],
            "same-family lighting": COLOR["agent_lighting"],
            "same-family occlusion": COLOR["agent_occlusion"],
            "joint-degradation": "#8C6BB1"}
    present = [t for t in order if t in set(df.team)]

    # 3.3 in = 84 mm, a little under half the 122 mm LNCS text width.
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(3.3, 1.72), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, DATASETS):
        sub = df[df.dataset == DS_TITLE.get(ds, ds)]
        if sub.empty:                       # csv stores display names
            sub = df[df.dataset == {"kinect": "KinectFaceDB", "lffd": "LFFD"}[ds]]
        sub = sub.set_index("team")
        for i, team in enumerate(present):
            r = sub.loc[team]
            v, lo, hi = r["equal vote rank-1"], r["CI low"], r["CI high"]
            ax.bar(i, v * 100, 0.66, color=cols[team], alpha=0.88,
                   edgecolor="none", zorder=2)
            ax.errorbar(i, v * 100,
                        yerr=[[max((v - lo) * 100, 0)], [max((hi - v) * 100, 0)]],
                        fmt="none", ecolor="#333333", elinewidth=0.7, capsize=1.6,
                        zorder=3)
        het = sub.loc["heterogeneous", "equal vote rank-1"] * 100
        ax.axhline(het, color="#999999", lw=0.6, dashes=(3, 2), zorder=1)
        ax.set_xticks(np.arange(len(present)))
        ax.set_xticklabels([short[t] for t in present], fontsize=5.2, rotation=30,
                           ha="right", rotation_mode="anchor")
        ax.set_title({"kinect": "KinectFaceDB", "lffd": "LFFD"}[ds], fontsize=6.6, pad=2.5)
        ax.set_ylim(60, 101)
        ax.tick_params(axis="y", labelsize=5.6)
        ax.grid(True, axis="y", lw=0.25, color="#e8e8e8")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    axes[0].set_ylabel("equal-vote\nrank-1 (%)", fontsize=6.0, linespacing=1.15)
    fig.subplots_adjust(left=0.165, right=0.985, top=0.855, bottom=0.315, wspace=0.09)
    fig.text(0.5, 0.022,
             "whiskers: 95% bootstrap CI;  dashed: the heterogeneous team",
             ha="center", va="bottom", fontsize=4.9, style="italic", color="#666666")
    save(fig, "fig_control")


# =============================================================================
FIGURES = [
    # the four figures the paper includes by name; these filenames are fixed
    ("1  framework", fig1_framework, "always"),
    ("2  degradation strip", fig2_degradation_strip, "needs source images + split.csv"),
    ("3  error venn", fig3_error_venn, "always"),
    ("7  gain landscape", fig7_gain_landscape, "needs stress_validation/teams.csv"),
    # the README versions
    ("README  results overview", results_overview, "always"),
    ("README  errors overview", errors_overview, "always"),
    ("README  degradations overview", degradations_overview,
     "needs source images + split.csv"),
    # the rest of the figure set
    ("4  DET curves", fig4_det_curves, "always"),
    ("5  severity sweep", fig5_severity_sweep, "needs stress_validation/"),
    ("6  score normalisation", fig6_score_normalisation, "always"),
    ("control  same-family teams", fig_control,
     "needs findings/24_team_rank1_ci.csv"),
    # supplementary
    ("supp  team ablation", supp_team_ablation, "always"),
    ("supp  strategy landscape", supp_strategy_landscape, "always"),
    ("supp  per variation", supp_per_variation, "needs split.csv"),
]


def main(verbose=False):
    style()
    print(f"figures -> {FIGDIR}\n")
    for name, fn, need in FIGURES:
        print(f"  figure {name}")
        try:
            fn()
        except Exception as exc:                                    # noqa: BLE001
            _skipped.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"    SKIPPED ({need}) -- {type(exc).__name__}: {exc}")
            if verbose:
                traceback.print_exc()

    print(f"\nbuilt {len(_built)} figure(s): {', '.join(_built) or 'none'}")
    if _skipped:
        print(f"skipped {len(_skipped)}:")
        for name, why in _skipped:
            print(f"  {name}: {why}")
        print("\nre-run with -v for full tracebacks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-v", "--verbose", action="store_true",
                   help="print the full traceback for every skipped figure")
    main(**vars(p.parse_args()))
