"""Shared presentation layer for the notebooks.

Display only: nothing here computes a result. Text is left-aligned, numbers are
right-aligned, and colour carries meaning (gain green, loss red, headline
accented).

    report.step(n, title, subtitle)   banner per pipeline stage
    report.note(text)                 one sentence under a result
    report.cards({...})               headline numbers
    report.table(df, caption)         tables
    report.strip / before_after       image rows
    report.curves(...)                CMC / ROC / error trade-off / quality
    report.metric_sheet(...)          FAR / FRR / EER / TAR panel
    report.gain_bars(...)             signed gains
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from IPython.display import HTML, display

# --- house palette ---------------------------------------------------------
INK = "#17171a"
BODY = "#3d3d42"
MUTED = "#6f6e76"
FAINT = "#9a999f"
RULE = "#e3e1da"
HAIR = "#f0eee8"
PANEL = "#f8f7f3"
BAND = "#f4f2ec"
PAPER = "#ffffff"

ACCENT, ACCENT_SOFT = "#2a6fd6", "#eaf1fc"
GOOD, GOOD_SOFT = "#0f7050", "#e6f4ee"
BAD, BAD_SOFT = "#b02a2a", "#fbebeb"
WARN, WARN_SOFT = "#9a6a00", "#fdf3de"

SERIES = ["#2a6fd6", "#e2622c", "#12a37a", "#c9a227", "#7a6fd6", "#c0426f", "#8a8880"]


def setup():
    """Apply the house matplotlib style. Call once, in the setup cell."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": RULE,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",          # "medium" is absent from DejaVu Sans
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "grid.color": HAIR,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "font.size": 9,
        "figure.dpi": 110,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "text.color": INK,
    })
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.width", 200)


# --- text blocks -----------------------------------------------------------
def title(text, subtitle=""):
    sub = (f'<div style="color:{MUTED};font-size:13.5px;margin-top:7px;max-width:840px;'
           f'line-height:1.62;text-align:left">{subtitle}</div>') if subtitle else ""
    display(HTML(
        f'<div style="background:{PAPER};text-align:left;border-bottom:2px solid {INK};'
        f'padding:14px 16px 12px;margin:8px 0 20px">'
        f'<div style="font-size:22px;color:{INK};font-weight:700;letter-spacing:-.01em;'
        f'text-align:left">{text}</div>{sub}</div>'))


def step(n, text, subtitle=""):
    sub = (f'<div style="color:{MUTED};font-size:12.5px;margin-top:4px;line-height:1.62;'
           f'max-width:800px;text-align:left">{subtitle}</div>') if subtitle else ""
    display(HTML(
        f'<div style="display:flex;gap:14px;align-items:flex-start;margin:28px 0 14px;'
        f'padding:12px 16px;background:{PANEL};border-left:4px solid {ACCENT};text-align:left">'
        f'<div style="font-size:11.5px;color:{ACCENT};font-weight:800;min-width:54px;'
        f'letter-spacing:.09em;padding-top:2px">STEP&nbsp;{n}</div>'
        f'<div style="text-align:left"><div style="font-size:15.5px;color:{INK};font-weight:700;'
        f'text-align:left">{text}</div>{sub}</div></div>'))


def note(text):
    display(HTML(
        f'<div style="margin:10px 0 16px;padding:10px 14px;border-left:2px solid {RULE};'
        f'background:{PAPER};color:{BODY};font-size:12.5px;line-height:1.72;max-width:860px;'
        f'text-align:left">{text}</div>'))


def caption(text):
    display(HTML(f'<div style="background:{PAPER};color:{MUTED};font-size:11.5px;'
                 f'margin:4px 0 0;padding:8px 12px 4px;text-align:left;font-weight:600">'
                 f'{text}</div>'))


def verdict(passed, text):
    c, soft, mark = (GOOD, GOOD_SOFT, "PASS") if passed else (BAD, BAD_SOFT, "FAIL")
    display(HTML(
        f'<div style="margin:12px 0;padding:11px 15px;border-left:4px solid {c};background:{soft};'
        f'font-size:13.5px;color:{INK};text-align:left;line-height:1.6">'
        f'<b style="color:{c};letter-spacing:.07em;font-weight:800">{mark}</b>'
        f'<span style="color:{RULE}"> &nbsp;|&nbsp; </span>{text}</div>'))


# --- numbers ---------------------------------------------------------------
def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}" if abs(v) < 10 else f"{v:,.2f}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v)


_TONES = {"good": (GOOD, GOOD_SOFT), "bad": (BAD, BAD_SOFT),
          "warn": (WARN, WARN_SOFT), "accent": (ACCENT, ACCENT_SOFT)}


def cards(values, note_text=""):
    """Headline numbers.

    Each value is a scalar, ``(value, subtitle)`` or ``(value, subtitle, tone)``
    where tone is "good", "bad", "warn" or "accent".
    """
    cells = []
    for k, raw in values.items():
        parts = list(raw) if isinstance(raw, tuple) else [raw]
        parts += [""] * (3 - len(parts))
        v, sub, tone = parts[0], parts[1] or "", parts[2] or None
        col, bg = _TONES.get(tone, (INK, PANEL))
        sub_html = (f'<div style="font-size:11px;color:{MUTED};margin-top:3px;text-align:left">'
                    f'{sub}</div>') if sub else ""
        cells.append(
            f'<div style="flex:1;min-width:130px;background:{bg};padding:12px 15px;'
            f'border-top:3px solid {col};text-align:left">'
            f'<div style="font-size:10.5px;color:{MUTED};letter-spacing:.06em;'
            f'text-transform:uppercase;font-weight:700;text-align:left">{k}</div>'
            f'<div style="font-size:21px;color:{col};font-weight:700;margin-top:4px;'
            f'text-align:left;letter-spacing:-.01em">{_fmt(v)}</div>{sub_html}</div>')
    display(HTML(f'<div style="display:flex;gap:9px;flex-wrap:wrap;margin:8px 0 6px">'
                 f'{"".join(cells)}</div>'))
    if note_text:
        note(note_text)


_PCT_HINTS = ("rate", "share", "found", "usable", "captured", "coverage", "reduction")
_SIGNED_HINTS = ("gain", "delta", "diff", "change", " vs ")


def table(df, caption_text="", highlight=None, pct=(), fmt="{:.4f}", signed=(), max_rows=None):
    """Styled table: text left, numbers right, zebra striping, signed columns coloured."""
    df = df.copy()
    if max_rows:
        df = df.head(max_rows)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    txt = [c for c in df.columns if c not in num]
    pct = set(pct) | {c for c in num if any(h in str(c).lower() for h in _PCT_HINTS)
                      and float(df[c].abs().max()) <= 1.5}
    signed = set(signed) | {c for c in num if any(h in str(c).lower() for h in _SIGNED_HINTS)}

    fmts = {}
    for c in num:
        if c in pct:
            fmts[c] = "{:.2%}"
        elif c in signed:
            fmts[c] = "{:+.4f}"
        elif pd.api.types.is_integer_dtype(df[c]):
            fmts[c] = "{:,.0f}"
        else:
            fmts[c] = fmt

    sty = (df.style.hide(axis="index").format(fmts).set_table_styles([
        {"selector": "", "props": [("border-collapse", "collapse"), ("margin", "0 0 12px"),
                                   ("background", PAPER), ("width", "auto")]},
        {"selector": "th", "props": [("background", PANEL), ("color", INK), ("font-weight", "700"),
                                     ("font-size", "11px"), ("letter-spacing", ".04em"),
                                     ("text-transform", "uppercase"), ("text-align", "left"),
                                     ("padding", "8px 12px"), ("border-bottom", f"2px solid {RULE}"),
                                     ("white-space", "nowrap")]},
        {"selector": "td", "props": [("font-size", "12.5px"), ("padding", "7px 12px"),
                                     ("border-bottom", f"1px solid {HAIR}"), ("color", BODY),
                                     ("background", PAPER), ("text-align", "left"),
                                     ("vertical-align", "top")]},
        {"selector": "tbody tr:nth-child(odd) td", "props": [("background", PAPER)]},
        {"selector": "tbody tr:nth-child(even) td", "props": [("background", BAND)]},
        {"selector": "tbody tr:hover td", "props": [("background", ACCENT_SOFT)]},
    ]))
    if num:
        sty = sty.set_properties(subset=num, **{"text-align": "right",
                                                "font-variant-numeric": "tabular-nums",
                                                "white-space": "nowrap"})
    if txt:
        sty = sty.set_properties(subset=txt, **{"text-align": "left"})
        sty = sty.set_properties(subset=[txt[0]], **{"font-weight": "600", "color": INK})

    for c in signed & set(num):
        sty = sty.map(lambda v: f"color:{GOOD};font-weight:700" if v > 0
                      else (f"color:{BAD};font-weight:700" if v < 0 else f"color:{MUTED}"),
                      subset=[c])
    for c in df.columns:
        if str(c).lower() in ("verdict", "status", "result"):
            sty = sty.map(lambda v: (f"color:{GOOD};font-weight:700" if "gain" in str(v).lower()
                                     else f"color:{BAD};font-weight:700" if "loss" in str(v).lower()
                                     else f"color:{MUTED}"), subset=[c])
    if highlight and highlight in df.columns:
        sty = sty.background_gradient(subset=[highlight], cmap="Blues",
                                      vmin=float(df[highlight].min()) - 1e-9,
                                      vmax=float(df[highlight].max()))
    if caption_text:
        caption(caption_text)
    display(sty)


# --- images ----------------------------------------------------------------
def _rgb(img):
    if img is None:
        return np.full((112, 112, 3), 236, np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _suptitle(fig, text, y=1.0):
    if text:
        fig.suptitle(text, fontsize=11, color=INK, y=y, x=0.005, ha="left", weight="bold")


def strip(images, captions=None, heading="", per_row=10, size=1.35, caption_text=""):
    images = list(images)
    n = len(images)
    if n == 0:
        return
    rows = int(np.ceil(n / per_row))
    cols = min(per_row, n)
    fig, ax = plt.subplots(rows, cols, figsize=(size * cols, size * 1.22 * rows), squeeze=False)
    for i in range(rows * cols):
        a = ax[i // cols][i % cols]
        a.axis("off")
        if i < n:
            a.imshow(_rgb(images[i]))
            if captions is not None:
                a.set_title(str(captions[i]), fontsize=7.5, color=MUTED, pad=3, weight="normal")
    _suptitle(fig, heading)
    fig.tight_layout()
    plt.show()
    if caption_text:
        caption(caption_text)


def before_after(clean, degraded, captions=None, heading="", size=1.6, caption_text=""):
    n = len(clean)
    fig, ax = plt.subplots(2, n, figsize=(size * n, size * 2.3), squeeze=False)
    for j in range(n):
        for r, imgs in ((0, clean), (1, degraded)):
            ax[r][j].imshow(_rgb(imgs[j]))
            ax[r][j].axis("off")
        if captions is not None:
            ax[0][j].set_title(str(captions[j]), fontsize=7.5, color=MUTED, pad=3)
    for r, lab, col in ((0, "clean", MUTED), (1, "branch sees", ACCENT)):
        ax[r][0].axis("on")
        ax[r][0].set_xticks([]); ax[r][0].set_yticks([])
        for s in ax[r][0].spines.values():
            s.set_visible(False)
        ax[r][0].set_ylabel(lab, fontsize=9, color=col, rotation=0, ha="right",
                            va="center", labelpad=14, weight="bold")
    _suptitle(fig, heading)
    fig.tight_layout()
    plt.show()
    if caption_text:
        caption(caption_text)


def embedding_panel(crops, embeddings, norms, heading="", caption_text=""):
    n = len(crops)
    fig, ax = plt.subplots(2, n, figsize=(1.7 * n, 3.2),
                           gridspec_kw={"height_ratios": [2.1, 1]}, squeeze=False)
    for j in range(n):
        ax[0][j].imshow(_rgb(crops[j])); ax[0][j].axis("off")
        ax[0][j].set_title(f"norm {norms[j]:.1f}", fontsize=8, color=ACCENT, pad=3, weight="bold")
        ax[1][j].imshow(np.asarray(embeddings[j]).reshape(1, -1), aspect="auto",
                        cmap="RdBu_r", vmin=-0.12, vmax=0.12)
        ax[1][j].set_xticks([]); ax[1][j].set_yticks([])
        for s in ax[1][j].spines.values():
            s.set_color(RULE)
    ax[1][0].set_ylabel("512\nnumbers", fontsize=8, color=MUTED, rotation=0,
                        ha="right", va="center", labelpad=16)
    _suptitle(fig, heading, y=1.02)
    fig.tight_layout()
    plt.show()
    if caption_text:
        caption(caption_text)


# --- standard metric figures ------------------------------------------------
def curves(cmc, roc_v, eer_v, heading="", quality=None, caption_text=""):
    ncols = 4 if quality is not None else 3
    fig, ax = plt.subplots(1, ncols, figsize=(3.5 * ncols, 2.8))

    ks = range(1, len(cmc) + 1)
    ax[0].plot(ks, cmc, color=SERIES[0], marker="o", ms=3.2, lw=1.8)
    ax[0].fill_between(ks, cmc, min(0.5, cmc[0] - .05), color=SERIES[0], alpha=.08)
    ax[0].set_title("Right answer in top k"); ax[0].set_xlabel("rank (k)")
    ax[0].set_ylabel("share of probes"); ax[0].set_ylim(min(0.5, cmc[0] - 0.05), 1.005)
    ax[0].grid(alpha=.7)

    ax[1].plot(roc_v["fpr"], roc_v["tpr"], color=SERIES[0], lw=1.9)
    ax[1].fill_between(roc_v["fpr"], roc_v["tpr"], color=SERIES[0], alpha=.08)
    ax[1].plot([0, 1], [0, 1], "--", c=FAINT, lw=.9)
    ax[1].set_title(f"ROC   AUC = {roc_v['auc']:.4f}")
    ax[1].set_xlabel("false accepts"); ax[1].set_ylabel("true accepts"); ax[1].grid(alpha=.7)

    ax[2].plot(eer_v["thr"], eer_v["far"], color=SERIES[1], lw=1.8, label="wrongly accepted (FAR)")
    ax[2].plot(eer_v["thr"], eer_v["frr"], color=SERIES[0], lw=1.8, label="wrongly rejected (FRR)")
    ax[2].axvline(eer_v["threshold"], ls="--", c=FAINT, lw=1)
    ax[2].plot([eer_v["threshold"]], [eer_v["eer"]], "o", ms=6, color=BAD, zorder=5)
    ax[2].annotate(f"EER {eer_v['eer']:.4f}", (eer_v["threshold"], eer_v["eer"]),
                   textcoords="offset points", xytext=(8, 8), fontsize=8, color=BAD, weight="bold")
    ax[2].set_title("Error trade-off"); ax[2].set_xlabel("decision threshold")
    ax[2].legend(); ax[2].grid(alpha=.7)

    if quality is not None:
        ax[3].hist(quality, bins=34, color=SERIES[2], alpha=.85, edgecolor="white", linewidth=.4)
        ax[3].axvline(float(np.median(quality)), ls="--", c=INK, lw=1)
        ax[3].set_title("Image-quality score"); ax[3].set_xlabel("0 = poor, 1 = clear")
        ax[3].set_xlim(0, 1); ax[3].grid(alpha=.7)

    _suptitle(fig, heading, y=1.04)
    fig.tight_layout()
    plt.show()
    if caption_text:
        caption(caption_text)


def metric_sheet(d, heading="", caption_text=""):
    """Render the full verification panel from metrics.verification_report()."""
    cards({
        "Rank-1": (d["rank-1"], "first guess correct", "accent"),
        "Rank-5": (d["rank-5"], "right name in top 5"),
        "EER": (d["EER"], f"threshold {d['EER threshold']:.3f}",
                "good" if d["EER"] < 0.03 else "warn"),
        "AUC": (d["AUC"], "separability"),
        "d-prime": (d["d-prime"], "genuine vs impostor gap"),
        "Failure to acquire": (d["FTA"], "no face found",
                               "bad" if d["FTA"] > 0.05 else None),
    })

    fig, ax = plt.subplots(1, 3, figsize=(11.4, 2.9))
    ax[0].hist(d["impostor"], bins=70, color=SERIES[1], alpha=.55, density=True,
               label="different people")
    ax[0].hist(d["genuine"], bins=45, color=SERIES[0], alpha=.75, density=True,
               label="same person")
    ax[0].axvline(d["EER threshold"], ls="--", c=INK, lw=1.1)
    ax[0].set_title("Score distributions"); ax[0].set_xlabel("similarity")
    ax[0].legend(); ax[0].grid(alpha=.7)

    ax[1].plot(d["thr"], d["far"], color=SERIES[1], lw=1.8, label="FAR")
    ax[1].plot(d["thr"], d["frr"], color=SERIES[0], lw=1.8, label="FRR")
    ax[1].axvline(d["EER threshold"], ls="--", c=FAINT, lw=1)
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-4, 1.3)
    ax[1].set_title("FAR and FRR vs threshold"); ax[1].set_xlabel("threshold")
    ax[1].legend(); ax[1].grid(alpha=.7, which="both")

    ax[2].plot(np.maximum(d["far"], 1e-5), np.maximum(d["frr"], 1e-5), color=SERIES[4], lw=1.9)
    ax[2].plot([max(d["EER"], 1e-5)], [max(d["EER"], 1e-5)], "o", ms=6, color=BAD, zorder=5)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlim(1e-4, 1); ax[2].set_ylim(1e-4, 1)
    ax[2].set_title("DET curve"); ax[2].set_xlabel("FAR"); ax[2].set_ylabel("FRR")
    ax[2].grid(alpha=.7, which="both")

    _suptitle(fig, heading, y=1.04)
    fig.tight_layout()
    plt.show()
    table(d["operating points"],
          "Operating points — pick a threshold and read both error rates off the same row")
    if caption_text:
        caption(caption_text)


def bars(labels, values, heading="", reference=None, reference_label="",
         highlight=(), xlabel="", caption_text=""):
    colors = [ACCENT if l in highlight else "#c3c1b8" for l in labels]
    fig, ax = plt.subplots(figsize=(8.2, 0.36 * len(labels) + 1.2))
    ax.barh(labels, values, color=colors, height=.7)
    ax.invert_yaxis()
    span = max(values) - min(values)
    ax.set_xlim(max(0, min(values) - span * 0.35 - 1e-4), min(1.0, max(values) + span * 0.2 + 1e-3))
    if reference is not None:
        ax.axvline(reference, ls="--", c=BAD, lw=1.2)
        ax.text(reference, -0.9, f" {reference_label}", color=BAD, fontsize=8,
                va="bottom", weight="bold")
    for y, v in enumerate(values):
        ax.text(v, y, f"  {v:.4f}", va="center", fontsize=8.5, color=INK, weight="bold")
    ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=.7)
    if heading:
        ax.set_title(heading, loc="left", pad=10)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.86, bottom=0.22)
    plt.show()
    if caption_text:
        caption(caption_text)


def gain_bars(labels, gains, heading="", xlabel="gain in rank-1 accuracy",
              ceiling=None, caption_text=""):
    """Signed bars: green above zero, red below, with an optional headroom line."""
    gains = [float(g) for g in gains]
    colors = [GOOD if g > 0 else BAD for g in gains]
    fig, ax = plt.subplots(figsize=(8.2, 0.36 * len(labels) + 1.3))
    ax.barh(labels, gains, color=colors, height=.7)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=1.1)
    hi_all = gains + ([float(ceiling)] if ceiling is not None else []) + [0.0]
    lo, hi = min(gains + [0.0]), max(hi_all)
    span = max(hi - lo, 1e-4)
    if ceiling is not None:
        ax.axvline(ceiling, ls="--", c=WARN, lw=1.4)
        ax.text(ceiling, -0.9, f"  ceiling {ceiling:+.4f}", color=WARN,
                fontsize=8, va="bottom", weight="bold")
    for y, g in enumerate(gains):
        ax.text(g + (span * .02 if g >= 0 else -span * .02), y, f"{g:+.4f}", va="center",
                ha="left" if g >= 0 else "right", fontsize=8.5,
                color=GOOD if g > 0 else BAD, weight="bold")
    ax.set_xlim(lo - span * 0.3, hi + span * 0.3)
    ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=.7)
    if heading:
        ax.set_title(heading, loc="left", pad=10)
    fig.subplots_adjust(left=0.32, right=0.97, top=0.85, bottom=0.22)
    plt.show()
    if caption_text:
        caption(caption_text)


def scatter(x, y, annotate=None, color_by=None, heading="", xlabel="", ylabel="",
            cbar_label="", diagonal=True, caption_text=""):
    """Trade-off scatter. ``annotate`` is a list of (x, y, label) triples."""
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    sc = ax.scatter(x, y, c=color_by if color_by is not None else SERIES[0],
                    cmap="RdYlGn" if color_by is not None else None,
                    s=34, alpha=.85, edgecolor="white", linewidth=.5)
    if color_by is not None:
        cb = fig.colorbar(sc, ax=ax, pad=.02)
        cb.set_label(cbar_label, fontsize=9, color=MUTED)
        cb.outline.set_edgecolor(RULE)
    if diagonal:
        lim = [min(min(x), min(y)), max(max(x), max(y))]
        ax.plot(lim, lim, "--", c=FAINT, lw=1)
    for xi, yi, li in (annotate or []):
        ax.annotate(li, (xi, yi), fontsize=7.5, color=INK,
                    textcoords="offset points", xytext=(7, 5), weight="bold")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(alpha=.7)
    if heading:
        ax.set_title(heading, loc="left", pad=10)
    fig.tight_layout()
    plt.show()
    if caption_text:
        caption(caption_text)


def heatmap(matrix, xlabels, ylabels, heading="", cbar_label="", fmt="{:.3f}",
            cmap="Blues", caption_text=""):
    matrix = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(0.95 * len(xlabels) + 2.8, 0.52 * len(ylabels) + 1.9))
    im = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=8)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
    vmid = (np.nanmax(matrix) + np.nanmin(matrix)) / 2
    for r in range(len(ylabels)):
        for c in range(len(xlabels)):
            v = matrix[r, c]
            if np.isfinite(v):
                ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        weight="bold", color="white" if v > vmid else INK)
    cb = fig.colorbar(im, ax=ax, pad=.02); cb.set_label(cbar_label, fontsize=9, color=MUTED)
    cb.outline.set_edgecolor(RULE)
    for s in ax.spines.values():
        s.set_visible(False)
    if heading:
        ax.set_title(heading, loc="left", pad=10)
    fig.tight_layout()
    plt.show()
    if caption_text:
        caption(caption_text)
