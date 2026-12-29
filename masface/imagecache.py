"""Downscaled image cache.

The IST-EURECOM LFFD renders are uncompressed BMPs of roughly 2022x1404x3
(~8.5 MB each, ~34 GB in total), so reading them dominates every detection pass.
This module builds a parallel tree of downscaled lossless PNG copies (long side
``CACHE_MAX_SIDE`` = 1024, giving 1024x711) and rewrites the split to point at
them.

Downscaling is part of the protocol: it is applied identically to gallery and
probes, before any degradation. It has little effect on the model inputs, which
are a 640x640 resize for SCRFD and a 112x112 crop for MagFace.
Images already at or below ``CACHE_MAX_SIDE`` (all of KinectFaceDB, at 256x256)
are used in place.
"""

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
from tqdm.auto import tqdm

from . import config


def cache_path_for(src, cache_dir=None, data_dir=None):
    """Mirror ``src`` under the cache directory, as .png.

    The relative layout of ``data/`` is preserved so a cached file is traceable
    back to its source by eye. Paths outside ``data/`` fall back to a flat name
    keyed by a hash of the absolute path.
    """
    cache_dir = Path(cache_dir or config.CACHE_DIR)
    data_dir = Path(data_dir or config.DATA_DIR)
    src = Path(src)
    try:
        rel = src.resolve().relative_to(data_dir.resolve())
    except ValueError:
        key = hashlib.sha1(str(src.resolve()).encode("utf-8")).hexdigest()[:16]
        rel = Path(f"_ext/{key}_{src.name}")
    return (cache_dir / rel).with_suffix(".png")


def _process_one(src, max_side, png_level, force):
    """Return (status, dst) for one image. Pure worker: no shared state."""
    dst = cache_path_for(src)
    if dst.exists() and not force:
        return "cached", dst
    img = cv2.imread(str(src))
    if img is None:
        return "unreadable", None
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return "in place", None
    scale = max_side / float(longest)
    out = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                     interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # temp name must keep the .png suffix: cv2 picks its encoder from the extension
    tmp = dst.with_name(f"{dst.stem}.{os.getpid()}.{threading.get_ident()}.tmp.png")
    if not cv2.imwrite(str(tmp), out, [cv2.IMWRITE_PNG_COMPRESSION, int(png_level)]):
        tmp.unlink(missing_ok=True)
        return "unreadable", None
    os.replace(tmp, dst)                  # atomic: a killed run never leaves a partial file
    return "written", dst


def build_cache(split, max_side=None, png_level=None, workers=None,
                force=False, desc="cache"):
    """Populate the cache for every image referenced by ``split``.

    Resumable: existing cache entries are skipped unless ``force``. Returns a
    one-row-per-status summary DataFrame.
    """
    max_side = max_side or config.CACHE_MAX_SIDE
    png_level = config.CACHE_PNG_LEVEL if png_level is None else png_level
    workers = workers or config.IO_WORKERS

    paths = list(dict.fromkeys(split["path"].tolist()))   # de-duplicate, keep order
    counts = {"written": 0, "cached": 0, "in place": 0, "unreadable": 0}
    bad = []

    def job(p):
        return p, _process_one(p, max_side, png_level, force)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for src, (status, _) in tqdm(ex.map(job, paths), total=len(paths), desc=desc):
            counts[status] += 1
            if status == "unreadable":
                bad.append(src)

    if bad:
        print(f"WARNING: {len(bad)} unreadable image(s), e.g. {bad[:3]}")

    cache_root = Path(config.CACHE_DIR)
    cached_bytes = (sum(f.stat().st_size for f in cache_root.rglob("*.png"))
                    if cache_root.exists() else 0)

    # The manifest records that a full pass completed, and with which settings.
    # Without it there is no way to tell "already small enough" apart from
    # "not cached yet", since both simply have no file in the cache tree.
    cache_root.mkdir(parents=True, exist_ok=True)
    (cache_root / "manifest.json").write_text(json.dumps({
        "dataset": config.DATASET,
        "max_side": int(max_side),
        "png_level": int(png_level),
        "source_images": len(paths),
        **counts,
        "bytes": int(cached_bytes),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2))

    return pd.DataFrame([{**counts,
                          "total": len(paths),
                          "cache size (GB)": round(cached_bytes / 1e9, 2)}])


def redirect_split(split, keep_source=True):
    """Point ``path`` at cached copies where they exist.

    Adds a ``source_path`` column so provenance survives in ``split.csv``.
    Images with no cache entry (already small enough) keep their original path,
    so the returned split is always complete and directly usable.
    """
    out = split.copy()
    if keep_source and "source_path" not in out.columns:
        out["source_path"] = out["path"]
    resolved = [str(cache_path_for(p)) if cache_path_for(p).exists() else p
                for p in out["path"]]
    out["path"] = resolved
    return out


def read_manifest():
    """Settings and counts from the last completed ``build_cache`` pass, or None."""
    p = Path(config.CACHE_DIR) / "manifest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (ValueError, OSError):
        return None
