"""Report the composition of the session-1 validation split. Read-only.

The severities were selected on session-1 data, subsampling the LFFD validation
probes to 10 per identity (seed 42). The selection is not re-run here; this
script reports what it was.

    python scripts/audit_validation.py

Writes findings/11_validation_split.csv (per-variation counts) and prints
gallery/probe disjointness, the probe counts, the severity-selection seed and the
image resolution each dataset is processed at.
"""

import os
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VAL_PER_ID = {"kinect": None, "lffd": 10}     # as used for severity selection
SELECTION_SEED = 7                            # selection degrader seed, all families
EXPECTED = {"kinect": (52, 416), "lffd": (100, 1900)}


def audit(dataset):
    os.environ["MASFACE_DATASET"] = dataset
    from masface import config, data

    config.set_dataset(dataset)
    split = data.build_validation_split()
    gal = split[split.role == "gallery"]
    prb = split[split.role == "probe"]

    print(f"\n=== {dataset}")
    print(f"  identities {gal.identity.nunique()} | gallery images {len(gal)} | "
          f"validation probes {len(prb)} | expected {EXPECTED[dataset]}")
    assert (len(gal), len(prb)) == EXPECTED[dataset], "validation split size changed"
    assert (split.session == 1).all(), "validation split leaked non-session-1 images"

    # Disjointness by image and by variation: the gallery variation must not
    # appear among the probes at all, not merely as a different file.
    gset, pset = set(gal.path), set(prb.path)
    shared_files = gset & pset
    shared_vars = set(gal.variation) & set(prb.variation)
    print(f"  gallery images appearing among validation probes: {len(shared_files)}")
    print(f"  gallery variations appearing among probes: {sorted(shared_vars) or 'none'}")

    per_id = VAL_PER_ID[dataset]
    used = data.balanced_sample(split, per_id=per_id) if per_id else prb
    print(f"  probes used for severity selection: {len(used)}"
          + (f" (balanced_sample per_id={per_id}, seed {config.RANDOM_SEED})" if per_id
             else " (all of them)"))
    assert not (set(used.path) & gset), "selection subsample includes a gallery image"

    counts = (used.groupby("variation").size().rename("probes in subsample")
              .reset_index().sort_values("variation"))
    counts.insert(0, "dataset", dataset)
    full = prb.groupby("variation").size().rename("probes available").reset_index()
    counts = counts.merge(full, on="variation", how="left")
    counts["identities"] = [used[used.variation == v].identity.nunique()
                            for v in counts.variation]

    img = cv2.imread(used.iloc[0].path)
    res = f"{img.shape[1]}x{img.shape[0]}" if img is not None else "unreadable"
    on_cache = "_cache" in str(used.iloc[0].path)
    print(f"  processed image resolution: {res} | read from downscaled cache: {on_cache}")

    return counts, {"dataset": dataset, "identities": int(gal.identity.nunique()),
                    "gallery images": len(gal), "validation probes available": len(prb),
                    "probes used for selection": int(len(used)),
                    "gallery images among probes": len(shared_files),
                    "gallery variations among probes": len(shared_vars),
                    "resolution": res, "read from cache": on_cache,
                    "selection degrader seed": SELECTION_SEED}


def main():
    counts, summary = [], []
    for ds in ("kinect", "lffd"):
        c, s = audit(ds)
        counts.append(c)
        summary.append(s)

    counts = pd.concat(counts, ignore_index=True)
    out = ROOT / "findings" / "11_validation_split.csv"
    counts.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print("\n--- per-variation counts in the probes used for severity selection ---")
    print(counts.to_string(index=False))
    print("\n--- summary ---")
    print(pd.DataFrame(summary).to_string(index=False))

    # Severity selection used one seed for every family; the branches use three
    # different ones. Same severities, different pixels.
    from masface import config
    print("\n--- seeds ---")
    print(f"  severity selection: seed {SELECTION_SEED} for all families "
          "(degradation.make_degrader(fam, sev, seed=7))")
    for ds in ("kinect", "lffd"):
        config.set_dataset(ds)
        spec = ", ".join(f"{n.replace('agent_','')}@{s['severity']:.1f} seed {s['seed']}"
                         for n, s in config.AGENTS.items())
        print(f"  {ds} branches at test time: {spec}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
