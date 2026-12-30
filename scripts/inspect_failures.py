"""Breakdown of the probes a fused system still gets wrong.

Two distinct failures hide behind one rank-1 error:

  acquisition   no branch detected a face, so nothing was matched. The fused
                score row is DEAD and every rule is wrong on that probe by
                construction: a detection problem.

  matching      at least one branch produced an embedding, but the fused score
                put another identity on top: a recognition problem. Splits
                further into a near miss (true identity still in the top 5) and
                a hard confusion.

Prints that split for every fusion rule, writes a per-probe CSV, and renders a
contact sheet showing the clean probe beside what each branch saw.

    python scripts/inspect_failures.py
    python scripts/inspect_failures.py --dataset kinect --strategy "z-norm equal"
    python scripts/inspect_failures.py --no-sheet          # table + CSV only

The contact sheet reads the original photos; --no-sheet needs only results/.

Output: findings/failures/<dataset>_<strategy>_probes.csv
        findings/failures/<dataset>_<strategy>_sheet.png
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from masface import config, degradation, fusion, metrics, results  # noqa: E402

OUT = ROOT / "findings" / "failures"
DATASETS = ["kinect", "lffd"]
AGENTS = ["agent_blur", "agent_lighting", "agent_occlusion"]
SHORT = {"agent_blur": "blur", "agent_lighting": "lighting",
         "agent_occlusion": "occlusion"}
# Ordered worst-to-best so the table reads as a ranking.
STRATEGIES = ["equal vote", "z-norm equal", "z-norm quality", "quality weighted",
              "median vote", "max confidence", "quality softmax",
              "quality sharpened", "borda rank", "best quality only"]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# --- loading ----------------------------------------------------------------
def load(ds):
    d = {a: np.load(ROOT / "results" / ds / a / "results.npz", allow_pickle=True)
         for a in AGENTS + ["baseline"]}
    ref = d[AGENTS[0]]["probe_ids"]
    for a in AGENTS + ["baseline"]:
        if not np.array_equal(d[a]["probe_ids"], ref):
            raise RuntimeError(f"{ds}/{a}: probe order differs from {AGENTS[0]}")
    return (d, d[AGENTS[0]]["probe_labels"].astype(str),
            d[AGENTS[0]]["gallery_labels"].astype(str), ref)


def fuse(d, strategy):
    return fusion.STRATEGIES[strategy](
        [d[a]["sim"] for a in AGENTS],
        [d[a]["quality"] for a in AGENTS],
        [d[a]["detected"] for a in AGENTS])


def split_errors(sim, usable, labels, gallery):
    """Partition rank-1 errors into acquisition / near miss / hard confusion."""
    ok1 = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
    ok5 = metrics.correct_at_rank(sim, labels, gallery, 5, usable)
    err = ~ok1
    return {"errors": err,
            "acquisition": err & ~usable,
            "near miss": err & usable & ok5,
            "hard": err & usable & ~ok5}


# --- 1. the breakdown table -------------------------------------------------
def breakdown(ds, verbose=True):
    d, labels, gallery, _ = load(ds)
    n = len(labels)
    ndet = np.stack([d[a]["detected"] for a in AGENTS]).sum(axis=0)

    if verbose:
        print(f"\n=== {ds}  ({n} probes, {len(gallery)} identities) ===")
        print("  per-branch failure to acquire (FTA):")
        for a in AGENTS:
            fta = int((~d[a]["detected"]).sum())
            print(f"    {SHORT[a]:<10s} {fta:4d}  ({fta / n:.2%})")
        print("  probes by number of branches that acquired a face:")
        for k in (0, 1, 2, 3):
            c = int((ndet == k).sum())
            print(f"    {k} branches  {c:5d}  ({c / n:.2%})"
                  + ("   <- unrecoverable by any fusion rule" if k == 0 and c else ""))

    rows = []
    for s in STRATEGIES:
        sim, usable = fuse(d, s)
        p = split_errors(sim, usable, labels, gallery)
        e = int(p["errors"].sum())
        rows.append({"dataset": ds, "strategy": s,
                     "rank-1": 1 - e / n, "errors": e,
                     "acquisition": int(p["acquisition"].sum()),
                     "near miss (top-5 ok)": int(p["near miss"].sum()),
                     "hard confusion": int(p["hard"].sum())})
    tab = pd.DataFrame(rows)
    if verbose:
        print("\n  rank-1 errors by cause:")
        print(tab.drop(columns="dataset").to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
    return tab


# --- 2. per-probe detail ----------------------------------------------------
def failing_probes(ds, strategy):
    d, labels, gallery, ids = load(ds)
    sim, usable = fuse(d, strategy)
    p = split_errors(sim, usable, labels, gallery)
    bad = np.where(p["errors"])[0]

    variation = results.probe_variations(ds, ids)
    order = np.argsort(-sim, axis=1)

    rows = []
    for i in bad:
        sid = int(ids[i])
        true_pos = np.where(gallery[order[i]] == labels[i])[0]
        cause = ("acquisition" if p["acquisition"][i] else
                 "near miss" if p["near miss"][i] else "hard confusion")
        rows.append({
            "sample_id": sid,
            "identity": labels[i],
            "variation": variation[i],
            "cause": cause,
            "branches that acquired": int(sum(d[a]["detected"][i] for a in AGENTS)),
            **{f"det {SHORT[a]}": bool(d[a]["detected"][i]) for a in AGENTS},
            **{f"q {SHORT[a]}": round(float(d[a]["quality"][i]), 3) for a in AGENTS},
            "predicted": gallery[order[i][0]] if usable[i] else "-",
            "rank of true identity": int(true_pos[0]) + 1 if true_pos.size else -1,
        })
    return pd.DataFrame(rows), d, labels, gallery


# --- 3. the contact sheet ---------------------------------------------------
def contact_sheet(ds, strategy, detail, max_rows=16):
    """Clean probe next to what each branch saw, one row per failing probe."""
    import cv2
    from masface import data

    config.set_dataset(ds)
    paths = data.load_split().set_index("sample_id")["path"]
    degraders = {a: degradation.agent_degrader(a) for a in AGENTS}
    shown = detail.head(max_rows)
    if shown.empty:
        print("  no failures to draw")
        return None

    nr = len(shown)
    fig, axes = plt.subplots(nr, 4, figsize=(6.4, 1.75 * nr), squeeze=False)
    plt.rcParams.update({"font.family": "serif"})

    for r, (_, row) in enumerate(shown.iterrows()):
        img = cv2.imread(paths.loc[row["sample_id"]])
        panels = [("clean", img)] + [
            (SHORT[a], degraders[a](img.copy(), int(row["sample_id"]))) for a in AGENTS]

        for c, (name, im) in enumerate(panels):
            ax = axes[r][c]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                title = name
                col = "#333333"
            else:
                a = AGENTS[c - 1]
                got = row[f"det {SHORT[a]}"]
                title = (f"{name}  {'found' if got else 'NO FACE'}"
                         f"  q={row[f'q {SHORT[a]}']:.2f}")
                col = "#1a7f4b" if got else "#c0392b"
            ax.set_title(title, fontsize=6.5, color=col, pad=2)
            for sp in ax.spines.values():
                sp.set_linewidth(1.0 if c and not row[f"det {SHORT[AGENTS[c - 1]]}"] else 0.4)
                sp.set_color("#c0392b" if c and not row[f"det {SHORT[AGENTS[c - 1]]}"]
                             else "#aaaaaa")

        verdict = ("no branch acquired a face" if row["cause"] == "acquisition"
                   else f"said {row['predicted']}, true identity ranked "
                        f"{row['rank of true identity']}")
        axes[r][0].set_ylabel(
            f"#{row['sample_id']}  id {row['identity']}\n{row['variation']}\n"
            f"{row['cause']}\n{verdict}",
            fontsize=5.8, rotation=0, ha="right", va="center", labelpad=46,
            color="#333333", linespacing=1.5)

    # top/bottom are set explicitly: the default 0.88 leaves empty space
    # proportional to the figure height, which is large on a 14-row sheet.
    fig.suptitle(f"{ds} — probes still wrong under '{strategy}' "
                 f"({len(detail)} of {len(load(ds)[1])})", fontsize=9,
                 y=1 - 0.12 / nr)
    fig.subplots_adjust(wspace=0.04, hspace=0.45,
                        top=1 - 0.32 / nr, bottom=0.01)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{ds}_{slug(strategy)}_sheet.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.relative_to(ROOT)}")
    if len(detail) > max_rows:
        print(f"  (sheet capped at {max_rows} of {len(detail)} failures; "
              f"raise --max-rows to see the rest)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS + ["all"], default="all")
    ap.add_argument("--strategy", default="equal vote", choices=STRATEGIES)
    ap.add_argument("--max-rows", type=int, default=16,
                    help="cap on rows drawn in the contact sheet")
    ap.add_argument("--no-sheet", action="store_true",
                    help="skip the images; print the table and write the CSV only")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    tables = []

    for ds in datasets:
        tab = breakdown(ds)
        tables.append(tab)

        detail, *_ = failing_probes(ds, args.strategy)
        csv = OUT / f"{ds}_{slug(args.strategy)}_probes.csv"
        detail.to_csv(csv, index=False)
        print(f"\n  '{args.strategy}' fails on {len(detail)} probes -> "
              f"{csv.relative_to(ROOT)}")
        if not detail.empty:
            cols = ["sample_id", "identity", "variation", "cause",
                    "branches that acquired", "predicted", "rank of true identity"]
            print(detail[cols].to_string(index=False))
        if not args.no_sheet:
            contact_sheet(ds, args.strategy, detail, args.max_rows)

    allt = pd.concat(tables, ignore_index=True)
    path = OUT / "error_causes.csv"
    allt.to_csv(path, index=False)
    print(f"\nbreakdown for every strategy -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
