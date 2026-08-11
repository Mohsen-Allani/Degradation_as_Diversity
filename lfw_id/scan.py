"""Index LFW and build the identification split.

Protocol (mirrors the Kinect/LFFD single-sample cross-session protocol as
closely as LFW allows):

  * keep only identities with MORE than ``MIN_TEST_IMAGES`` images;
  * one gallery image per identity, the rest are probes;
  * closed set — every probe identity is enrolled, so rank-1 is well defined.

LFW has no sessions and no variation labels, so two columns carry placeholders:
``session`` is 0 (not applicable) and ``variation`` is "unlabelled". Every other
column matches the schema notebooks 01-05 consume, which is why the existing
fusion and metrics code reads these results unchanged.

Severity selection must not see the test identities, so a disjoint validation
pool is carved out by image count: identities with VALID_MIN..VALID_MAX images
enrol and probe among themselves and are never scored in the main experiment.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .patch import LFW_IMAGE_ROOT

# Identity is the folder name; the trailing 4-digit index orders the images.
LFW_PATTERN = re.compile(r"^(?P<name>.+)_(?P<idx>\d{4})\.(jpg|jpeg|png)$", re.I)

MIN_TEST_IMAGES = 11        # "more than 10"
VALID_MIN_IMAGES = 5        # validation pool: enough images to enrol + probe
VALID_MAX_IMAGES = 10       # strictly below the test threshold => disjoint


def scan_lfw(root=None):
    """Index every LFW image into DataFrame(identity, path, image_index)."""
    root = Path(root or LFW_IMAGE_ROOT)
    if not root.exists():
        raise FileNotFoundError(
            f"LFW image root not found at {root}. Expected the per-person folder "
            "layout (lfw/<Person_Name>/<Person_Name>_0001.jpg).")
    rows = []
    for pid_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(pid_dir.iterdir()):
            m = LFW_PATTERN.match(f.name)
            if not m:
                continue
            rows.append({"identity": pid_dir.name,
                         "path": str(f.resolve()),
                         "image_index": int(m.group("idx"))})
    df = pd.DataFrame(rows, columns=["identity", "path", "image_index"])
    if df.empty:
        raise RuntimeError(f"no LFW images matched under {root}")
    return df.sort_values(["identity", "image_index"]).reset_index(drop=True)


def identity_counts(df):
    return df.groupby("identity").size().rename("n_images").reset_index()


def select_identities(df, min_images=MIN_TEST_IMAGES,
                      valid_min=VALID_MIN_IMAGES, valid_max=VALID_MAX_IMAGES):
    """Return (test_identities, validation_identities) — disjoint by construction."""
    counts = identity_counts(df)
    test = sorted(counts.loc[counts.n_images >= min_images, "identity"])
    valid = sorted(counts.loc[(counts.n_images >= valid_min) &
                              (counts.n_images <= valid_max), "identity"])
    assert not (set(test) & set(valid)), "test and validation identities overlap"
    return test, valid


def build_frame(df, identities, id_offset=0):
    """Frame of every image of ``identities``, with stable sample_ids.

    ``sample_id`` is assigned from the (identity, image_index) ordering, so it is
    reproducible across runs and machines. Degradation randomness is keyed by it,
    which is what makes the branch images byte-identical between runs.
    """
    frame = df[df.identity.isin(set(identities))].copy()
    frame = frame.sort_values(["identity", "image_index"]).reset_index(drop=True)
    frame.insert(0, "sample_id", np.arange(len(frame), dtype="int64") + id_offset)
    frame["session"] = 0                    # LFW has no sessions
    frame["variation"] = "unlabelled"       # LFW has no variation labels
    return frame


def assign_roles(frame, quality=None, detected=None, mode="quality"):
    """Mark exactly one gallery image per identity; every other image is a probe.

    mode="quality"  gallery = the image with the highest MagFace feature norm
                    among the images where a face was detected (the clean-pass
                    quality signal). This is the closest LFW analogue of the
                    neutral frontal enrolment shot used on Kinect and LFFD.
    mode="first"    gallery = the lowest image index (_0001). No model involved.

    ``quality`` and ``detected`` are arrays aligned with ``frame`` row order.
    """
    frame = frame.copy()
    frame["role"] = "probe"

    if mode == "first":
        picks = frame.groupby("identity")["image_index"].idxmin()
    elif mode == "quality":
        if quality is None:
            raise ValueError("mode='quality' needs the clean-pass feature norms")
        q = np.asarray(quality, dtype=float).copy()
        if detected is not None:
            q = np.where(np.asarray(detected, dtype=bool), q, -np.inf)
        frame["_q"] = q
        # ties and all-undetected identities fall back to the lowest image index
        frame["_tiebreak"] = -frame["image_index"].to_numpy()
        picks = (frame.sort_values(["_q", "_tiebreak"], ascending=False)
                      .groupby("identity", sort=False).head(1).index)
        frame = frame.drop(columns=["_q", "_tiebreak"])
    else:
        raise ValueError(f"unknown gallery selection mode {mode!r}")

    frame.loc[picks, "role"] = "gallery"
    n_gal = int((frame.role == "gallery").sum())
    assert n_gal == frame.identity.nunique(), "expected exactly one gallery image per identity"
    return frame[["sample_id", "identity", "path", "role", "session",
                  "variation", "image_index"]]
