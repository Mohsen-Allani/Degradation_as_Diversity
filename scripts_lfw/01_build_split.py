"""Step 1 — build the LFW identification split.

    python scripts_lfw/01_build_split.py
    python scripts_lfw/01_build_split.py --gallery first     # no-model alternative
    python scripts_lfw/01_build_split.py --force             # redo the clean pass

What it does
  1. indexes LFW and keeps identities with more than 10 images (test pool) plus a
     disjoint pool of identities with 5-10 images (validation, used only for
     severity selection);
  2. runs one clean detection + embedding pass over both pools and caches it;
  3. enrols, per identity, the image with the highest MagFace feature norm, and
     makes every remaining image a probe;
  4. writes split.csv, split_validation.csv and composition.csv.

The cached clean pass is reused by step 3, so the clean baseline costs no extra
GPU time. Note the enrolment bias this introduces: choosing the highest-quality
image with the same model that is later scored makes the gallery slightly
easier than a random draw. It is the LFW analogue of enrolling the neutral
frontal shot on Kinect/LFFD, and --gallery first is available as the unbiased
control.
"""

import argparse
import json

import numpy as np
import pandas as pd

from _common import ROOT, use, detect
from lfw_id import scan

VALIDATION_OFFSET = 1_000_000   # keeps validation sample_ids disjoint from test


def clean_pass(frame, cache, force=False):
    """Detect + embed every image once, cached to disk."""
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        if np.array_equal(z["sample_id"], frame.sample_id.to_numpy()):
            print(f"clean pass: loaded {len(z['sample_id'])} rows from cache")
            return z["emb"], z["norm"], z["detected"].astype(bool)
        print("clean pass: cached sample order differs, recomputing")

    from masface import pipeline
    from masface.detection import Detector
    from masface.recognition import MagFaceEmbedder
    from masface import runtime

    detector, embedder = Detector(), MagFaceEmbedder()
    try:
        aligned, detected, _ = detect(detector, frame, desc="clean detect")
        emb, norm = pipeline.embed_frame(embedder, aligned, detected, desc="clean embed")
    finally:
        runtime.finish(detector, embedder, shutdown=False, verbose=False)

    np.savez_compressed(cache, sample_id=frame.sample_id.to_numpy(),
                        emb=emb.astype(np.float32), norm=norm.astype(np.float32),
                        detected=np.asarray(detected))
    print(f"clean pass: computed and cached | detection rate {detected.mean():.4f}")
    return emb, norm, np.asarray(detected, dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", choices=["quality", "first"], default="quality",
                    help="how the single enrolment image per identity is chosen")
    ap.add_argument("--min-images", type=int, default=scan.MIN_TEST_IMAGES,
                    help="keep identities with at least this many images (default 11 = 'more than 10')")
    ap.add_argument("--force", action="store_true", help="recompute the clean pass")
    args = ap.parse_args()

    config = use("lfw_id")
    art = config.ARTIFACTS_DIR
    print(f"dataset   : {config.DATASET}")
    print(f"artifacts : {art}")

    df = scan.scan_lfw()
    test_ids, valid_ids = scan.select_identities(df, min_images=args.min_images)
    print(f"LFW indexed: {len(df)} images / {df.identity.nunique()} identities")
    print(f"test pool  : {len(test_ids)} identities (>= {args.min_images} images)")
    print(f"valid pool : {len(valid_ids)} identities ({scan.VALID_MIN_IMAGES}-{scan.VALID_MAX_IMAGES} images)")

    test_frame = scan.build_frame(df, test_ids)
    valid_frame = scan.build_frame(df, valid_ids, id_offset=VALIDATION_OFFSET)

    # one pass over both pools together, so the cache covers everything
    both = pd.concat([test_frame, valid_frame], ignore_index=True)
    emb, norm, detected = clean_pass(both, art / "clean_pass.npz", force=args.force)

    n_test = len(test_frame)
    test_split = scan.assign_roles(test_frame, quality=norm[:n_test],
                                   detected=detected[:n_test], mode=args.gallery)
    valid_split = scan.assign_roles(valid_frame, quality=norm[n_test:],
                                    detected=detected[n_test:], mode=args.gallery)

    from masface import data
    data.save_split(test_split)
    valid_split.to_csv(art / "split_validation.csv", index=False)

    comp = []
    for tag, sp in (("test", test_split), ("validation", valid_split)):
        g = sp[sp.role == "gallery"]
        p = sp[sp.role == "probe"]
        comp.append({"pool": tag, "identities": sp.identity.nunique(),
                     "gallery images": len(g), "probes": len(p),
                     "probes per identity (mean)": round(len(p) / max(1, sp.identity.nunique()), 2),
                     "probes per identity (min)": int(p.groupby("identity").size().min()),
                     "probes per identity (max)": int(p.groupby("identity").size().max())})
    comp = pd.DataFrame(comp)
    comp.to_csv(art / "composition.csv", index=False)
    print("\n" + comp.to_string(index=False))

    (art / "protocol.json").write_text(json.dumps({
        "dataset": "lfw_id",
        "min_images_per_identity": args.min_images,
        "gallery_selection": args.gallery,
        "gallery_per_identity": 1,
        "closed_set": True,
        "validation_identity_range": [scan.VALID_MIN_IMAGES, scan.VALID_MAX_IMAGES],
        "clean_detection_rate": float(detected.mean()),
    }, indent=2))
    print(f"\nsplit written to {(art / 'split.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
