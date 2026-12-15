"""Dataset indexing and the shared gallery/probe split.

Supports KinectFaceDB and IST-EURECOM LFFD, selected by ``config.DATASET``. The
split is computed once, saved, and reloaded unchanged by every branch and by the
fusion step, so all systems are scored on the same probes.
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd

from . import config


# --- KinectFaceDB (EURECOM) ------------------------------------------------
# Filenames encode subject, session and variation, e.g. rgb_0001_s1_Neutral.bmp.
KINECT_PATTERN = re.compile(
    r"^rgb_(?P<pid>\d{4})_s(?P<session>\d)_(?P<variation>[A-Za-z]+)\.bmp$", re.I)


def scan_kinect(root=config.KINECT_ROOT):
    """Index every RGB BMP into DataFrame(identity, path, session, variation).

    ``identity`` stays a zero-padded string ("0001") so leading zeros are kept.
    """
    rows = []
    for folder in ("Train", "Test"):
        for f in sorted((Path(root) / folder).rglob("*.bmp")):
            m = KINECT_PATTERN.match(f.name)
            if not m:
                continue
            g = m.groupdict()
            rows.append({
                "identity":  g["pid"],
                "path":      str(f.resolve()),
                "session":   int(g["session"]),
                "variation": g["variation"],
            })
    return pd.DataFrame(rows, columns=["identity", "path", "session", "variation"])


def build_kinect_split(df,
                       gallery_variations=config.KINECT_GALLERY_VARIATIONS,
                       probe_variations=config.KINECT_PROBE_VARIATIONS):
    """Cross-session protocol: session-1 gallery variations enrol, session-2
    probe variations test. Single-sample enrolment when one gallery variation."""
    g = df[(df.session == 1) & (df.variation.isin(gallery_variations))].copy()
    g["role"] = "gallery"
    p = df[(df.session == 2) & (df.variation.isin(probe_variations))].copy()
    p["role"] = "probe"
    split = pd.concat([g, p], ignore_index=True)
    split.insert(0, "sample_id", np.arange(len(split), dtype="int64"))
    # the shared split schema every notebook and script consumes
    return split[["sample_id", "identity", "path", "role", "session", "variation"]]


# --- IST-EURECOM LFFD (light field) ----------------------------------------
# No session/subject in the filename: the Train/Test folder is the session and the
# parent folder is the subject; the 3-letter stem (e.g. NFF) is the variation.
def _lffd_cache_root():
    """The cached LFFD tree, if the downscaled copies are on disk.

    ``build_cache`` mirrors ``data/`` under the cache directory, so the cached
    LFFD renders live at ``CACHE_DIR/LFFD_Database`` as PNGs.
    """
    root = Path(config.CACHE_DIR) / Path(config.LFFD_ROOT).name
    return root if root.exists() else None


def scan_lffd(root=config.LFFD_ROOT, allow_cache=True):
    """Index every LFFD render into DataFrame(identity, path, session, variation).

    ``identity`` stays the zero-padded folder name ("001") so leading zeros
    survive.

    The source renders are ~8.5 MB BMPs (~34 GB in total). When the source tree
    is absent, the downscaled PNG cache (long side ``CACHE_MAX_SIDE``) is scanned
    instead: it mirrors the same Train/Test and per-identity layout under the same
    sorted names, so the sample_id ordering that keys the degradation RNG is
    identical either way.
    """
    rows = []
    for folder, session in (("Train", 1), ("Test", 2)):
        base = Path(root) / folder
        pattern = "*.bmp"
        if not base.exists() or not any(base.rglob(pattern)):
            cache_root = _lffd_cache_root() if allow_cache else None
            if cache_root is None or not (cache_root / folder).exists():
                continue
            base, pattern = cache_root / folder, "*.png"
        for pid_dir in sorted(base.iterdir()):
            if not pid_dir.is_dir():
                continue
            for f in sorted(pid_dir.glob(pattern)):
                rows.append({
                    "identity":  pid_dir.name,
                    "path":      str(f.resolve()),
                    "session":   session,
                    "variation": f.stem.upper(),
                })
    return pd.DataFrame(rows, columns=["identity", "path", "session", "variation"])


def build_lffd_split(df,
                     gallery_variations=config.LFFD_GALLERY_VARIATIONS,
                     probe_variations=config.LFFD_PROBE_VARIATIONS):
    """Cross-session protocol mirroring Kinect: session-1 neutral (NFF) enrols,
    all session-2 variations test. Single-sample enrolment (one gallery variation)."""
    g = df[(df.session == 1) & (df.variation.isin(gallery_variations))].copy()
    g["role"] = "gallery"
    p = df[(df.session == 2) & (df.variation.isin(probe_variations))].copy()
    p["role"] = "probe"
    split = pd.concat([g, p], ignore_index=True)
    split.insert(0, "sample_id", np.arange(len(split), dtype="int64"))
    return split[["sample_id", "identity", "path", "role", "session", "variation"]]


# --- validation split (session 1 only) --------------------------------------
def build_validation_split():
    """Session-1-only split, used to select every fitted value.

    Gallery: the session-1 neutral enrolment image, as in the test protocol.
    Probes: every other session-1 variation. Session 2 is never touched, so
    severities and calibration are chosen on data disjoint from the test set,
    which is the role the LFFD authors give session-1 images in Protocol 1.
    """
    if config.DATASET == "kinect":
        df, gal_vars = scan_kinect(), config.KINECT_GALLERY_VARIATIONS
        probe_vars = [v for v in config.KINECT_PROBE_VARIATIONS if v not in gal_vars]
    elif config.DATASET == "lffd":
        df, gal_vars = scan_lffd(), config.LFFD_GALLERY_VARIATIONS
        probe_vars = [v for v in config.LFFD_PROBE_VARIATIONS if v not in gal_vars]
    else:
        raise ValueError(
            f"validation split is per-dataset; DATASET is {config.DATASET!r} "
            "(call config.set_dataset('kinect') or config.set_dataset('lffd') first)")
    g = df[(df.session == 1) & (df.variation.isin(gal_vars))].copy()
    g["role"] = "gallery"
    p = df[(df.session == 1) & (df.variation.isin(probe_vars))].copy()
    p["role"] = "probe"
    split = pd.concat([g, p], ignore_index=True)
    split.insert(0, "sample_id", np.arange(len(split), dtype="int64"))
    return split[["sample_id", "identity", "path", "role", "session", "variation"]]


# --- dataset-agnostic entry point ------------------------------------------
def build_dataset_split():
    """Build the shared gallery/probe split for the dataset in ``config.DATASET``."""
    if config.DATASET == "kinect":
        return build_kinect_split(scan_kinect())
    if config.DATASET == "lffd":
        return build_lffd_split(scan_lffd())
    raise ValueError(
        f"unknown DATASET {config.DATASET!r} (expected 'kinect' or 'lffd')")


# --- shared split helpers ---------------------------------------------------
def gallery_label_order(split):
    """Fixed gallery identity order: the column order of every score matrix."""
    return sorted(split.loc[split.role == "gallery", "identity"].unique().tolist())


def save_split(split, path=None):
    path = Path(path or config.ARTIFACTS_DIR / "split.csv")
    split.to_csv(path, index=False)
    return path


def rebase_path(p, data_dir=None):
    """Re-root an absolute image path onto this checkout's ``data/`` directory.

    ``split.csv`` stores absolute paths, so a split saved before the repository
    moved points at a directory that no longer exists. Unrebased, that fails
    silently: ``cv2.imread`` returns None and every image is recorded as a
    detection miss. Rebasing keys on the last ``data`` component of the stored
    path and leaves anything it cannot place untouched. ``sample_id`` is not
    involved, so the degradation RNG is unaffected.
    """
    data_dir = Path(data_dir or config.DATA_DIR)
    s = str(p)
    if Path(s).exists():
        return s
    parts = s.replace("\\", "/").split("/")
    for i in range(len(parts) - 1, -1, -1):          # last "data" wins
        if parts[i] == data_dir.name:
            cand = data_dir.joinpath(*parts[i + 1:])
            if cand.exists():
                return str(cand)
            break
    return s


def load_split(path=None, rebase=True):
    path = Path(path or config.ARTIFACTS_DIR / "split.csv")
    # identity/role/source kept as strings so zero-padded ids ("0001") survive.
    split = pd.read_csv(path, dtype={"identity": str, "role": str, "source": str,
                                     "path": str, "source_path": str})
    if rebase:
        for col in ("path", "source_path"):
            if col in split.columns:
                split[col] = [rebase_path(p) for p in split[col]]
        missing = int(sum(not Path(p).exists() for p in split["path"]))
        if missing:
            raise FileNotFoundError(
                f"{missing} of {len(split)} images in {path} do not exist, even after "
                f"rebasing onto {config.DATA_DIR}. Refusing to run: every missing image "
                "would be silently recorded as a detection failure. Check that the "
                "dataset (or its image cache) is present.")
    return split


def one_per_variation(split, role="probe", seed=config.RANDOM_SEED):
    """One sample image per variation, each drawn from a different identity.

    Used for the data overview figure, so that it shows the variations rather
    than one person. Reuses an identity only if there are more variations than
    identities.
    """
    if "variation" not in split.columns:
        return split[split.role == role].sample(min(8, (split.role == role).sum()),
                                                random_state=seed)
    frame = split[split.role == role]
    rng = np.random.default_rng(seed)
    used, rows = set(), []
    for var in sorted(frame["variation"].unique()):
        pool = frame[frame.variation == var]
        free = pool[~pool.identity.isin(used)]
        pick = (free if len(free) else pool).iloc[int(rng.integers(0, max(1, len(free) or len(pool))))]
        used.add(pick.identity)
        rows.append(pick)
    return pd.DataFrame(rows).reset_index(drop=True)


def balanced_sample(split, per_id=2, role="probe", seed=config.RANDOM_SEED):
    """A small identity-balanced subset. Shuffle first, then head(n) per group.

    ``groupby().apply()`` drops the grouping columns in pandas 3.x; this form is
    stable across versions and unbiased because the shuffle precedes the cut.
    """
    frame = split[split.role == role]
    return (frame.sample(frac=1.0, random_state=seed)
                 .groupby("identity", sort=False).head(per_id)
                 .sort_values("sample_id").reset_index(drop=True))
