"""Build the downscaled image cache for the active dataset.

Run this once, outside Jupyter, before the notebooks:

    python scripts/build_cache.py                  # uses config.DATASET
    python scripts/build_cache.py --dataset lffd
    python scripts/build_cache.py --max-side 768 --workers 12

Resumable: rerunning skips whatever is already cached, so a long pass over a
slow disk can be interrupted and continued.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("kinect", "lffd"), default=None,
                    help="override config.DATASET (kinect | lffd)")
    ap.add_argument("--max-side", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="re-encode existing entries")
    args = ap.parse_args()

    from masface import config
    if args.dataset:
        config.set_dataset(args.dataset)
    from masface import data, imagecache

    print(f"dataset    : {config.DATASET}")
    print(f"cache dir  : {config.CACHE_DIR}")
    print(f"max side   : {args.max_side or config.CACHE_MAX_SIDE} px")
    print(f"workers    : {args.workers or config.IO_WORKERS}")

    split = data.build_dataset_split()
    print(f"images     : {len(split)}")

    t0 = time.time()
    stats = imagecache.build_cache(split, max_side=args.max_side,
                                   workers=args.workers, force=args.force)
    print(stats.to_string(index=False))
    print(f"elapsed    : {time.time() - t0:.1f}s")
    print("\nThe cache is picked up automatically by the pipeline.")


if __name__ == "__main__":
    main()
