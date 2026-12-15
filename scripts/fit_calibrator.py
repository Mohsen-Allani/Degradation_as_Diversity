"""Fit the test-time quality calibrator on session-1 data only.

Logistic map, centre = median, slope = half the inter-quartile range, floor 0.01,
fitted on session-1 magnitudes: the clean gallery plus the validation probes
degraded by each branch at its selected severity and seed.

    python scripts/fit_calibrator.py --dataset kinect
    python scripts/fit_calibrator.py --dataset lffd
    python scripts/fit_calibrator.py --diagnostics-only    # no GPU, both datasets

Needs the GPU on the first run per dataset; the magnitudes are cached under
artifacts/<dataset>/, so every later refit and diagnostic is CPU-only. Writes
artifacts/<dataset>/quality_calibrator.json and
findings/08_calibrator_session1.csv.
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def fit_one(dataset, force=False):
    os.environ["MASFACE_DATASET"] = dataset
    from masface import calibration, config, runtime
    from masface.detection import Detector
    from masface.recognition import MagFaceEmbedder

    config.set_dataset(dataset)
    print(f"\n=== {dataset} | severities from {config.AGENTS_SOURCE}")
    for name, spec in config.AGENTS.items():
        print(f"    {name:16s} {spec['family']:13s} severity {spec['severity']:.2f} "
              f"seed {spec['seed']}")

    need_gpu = force or not calibration.cache_path().exists()
    detector = embedder = None
    if need_gpu:
        detector, embedder = Detector(), MagFaceEmbedder()
    norms, meta = calibration.collect_session1_norms(detector, embedder, force=force)
    calib, clean_only = calibration.fit(norms)
    if detector is not None:
        runtime.release(detector, embedder)

    print(f"    fitted on {meta['n_gallery']} clean gallery + "
          f"{len(config.AGENTS)} x {meta['n_validation_probes']} degraded validation probes")
    print(f"    centre {calib.center:.4f}  slope {calib.scale:.4f}  "
          f"fitted_on {calib.fitted_on!r}")

    diag = calibration.diagnostics(norms, calib, clean_only)
    diag.insert(0, "dataset", dataset)
    return diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kinect", "lffd"],
                    help="omit to do both")
    ap.add_argument("--force", action="store_true",
                    help="recompute the cached session-1 magnitudes on the GPU")
    ap.add_argument("--diagnostics-only", action="store_true",
                    help="refit and report from cached magnitudes; never loads a model")
    args = ap.parse_args()

    datasets = [args.dataset] if args.dataset else ["kinect", "lffd"]
    rows = []
    for ds in datasets:
        if args.diagnostics_only:
            os.environ["MASFACE_DATASET"] = ds
            from masface import calibration, config
            config.set_dataset(ds)
            norms, _ = calibration.load_norms(ds)
            calib, clean_only = calibration.fit(norms)
            d = calibration.diagnostics(norms, calib, clean_only)
            d.insert(0, "dataset", ds)
            rows.append(d)
        else:
            rows.append(fit_one(ds, force=args.force))

    diag = pd.concat(rows, ignore_index=True)
    out = ROOT / "findings" / "08_calibrator_session1.csv"
    out.parent.mkdir(exist_ok=True)
    diag.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print("\n" + diag.round(4).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
