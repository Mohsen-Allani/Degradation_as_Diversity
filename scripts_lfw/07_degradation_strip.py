"""Step 7 — qualitative figure: what each branch actually sees.

    python scripts_lfw/07_degradation_strip.py
    python scripts_lfw/07_degradation_strip.py --datasets lfw_id --n 4 --pdf

For each dataset, picks a few probe images and shows the clean frame beside the
blur, lighting and occlusion versions at the severities that dataset actually
used. The degraders are deterministic in the sample_id, so these are the exact
pixels the branches were scored on.

Needs the image files on disk (unlike steps 5 and 6, which read only results).
Splits record absolute paths, so a split built under a different project root
would otherwise yield blank panels; every path is rebased onto the current root,
and rows that still cannot be opened are skipped rather than drawn empty.
"""

import argparse

import cv2
import numpy as np
import pandas as pd

from _common import (ROOT, use, apply_style, save, resolve_image_path,
                     BRANCHES, BRANCH_SHORT, DS_TITLE)

OUTDIR = ROOT / "figures" / "report"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["kinect", "lffd", "lfw_id"])
    ap.add_argument("--n", type=int, default=3, help="probe images per dataset")
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()

    plt = apply_style()
    for name in args.datasets:
        config = use(name)
        from masface import data, degradation

        split_path = config.ARTIFACTS_DIR / "split.csv"
        if not split_path.exists():
            print(f"skipping {name}: no split.csv")
            continue
        split = data.load_split(split_path)
        probes = split[split.role == "probe"].reset_index(drop=True)

        # Sample only from rows whose image can actually be opened, so a split
        # built under a different project root does not produce blank panels.
        pool = probes.sample(frac=1.0, random_state=7)
        rows, missing = [], 0
        for _, r in pool.iterrows():
            resolved = resolve_image_path(r)
            if resolved is None:
                missing += 1
                continue
            r = r.copy()
            r["path"] = str(resolved)
            rows.append(r)
            if len(rows) == args.n:
                break
        if not rows:
            print(f"skipping {name}: none of its images could be opened "
                  f"(checked {len(pool)} rows; the split may point at another project root)")
            continue
        if missing:
            print(f"  {name}: skipped {missing} unreadable path(s) before finding {len(rows)} images")
        picks = pd.DataFrame(rows).reset_index(drop=True)

        cols = ["clean"] + [BRANCH_SHORT[b] for b in BRANCHES]
        fig, axes = plt.subplots(len(picks), len(cols),
                                 figsize=(2.1 * len(cols), 2.1 * len(picks)))
        axes = np.atleast_2d(axes)
        for r, row in picks.iterrows():
            img = cv2.imread(row.path)
            if img is None:
                continue
            views = [img] + [degradation.agent_degrader(b)(img, int(row.sample_id))
                             for b in BRANCHES]
            for c, (view, title) in enumerate(zip(views, cols)):
                ax = axes[r, c]
                ax.imshow(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                if r == 0:
                    sev = "" if c == 0 else f"\ns={config.AGENTS[BRANCHES[c-1]]['severity']:.2f}"
                    ax.set_title(f"{title}{sev}", fontsize=9)
        fig.suptitle(DS_TITLE[name], y=1.0, fontsize=11)
        fig.tight_layout()
        save(fig, OUTDIR, f"R10_views_{name.replace('_id', '')}", args.pdf)


if __name__ == "__main__":
    main()
