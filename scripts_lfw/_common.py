"""Shared bootstrap for every script in scripts_lfw/.

Adds the project root to sys.path, activates the requested dataset, and holds the
plotting style used by the report figures so all datasets look identical.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MASFACE_NUM_THREADS", "0")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lfw_id import patch  # noqa: E402

DATASETS = ["kinect", "lffd", "lfw_id"]
DS_TITLE = {"kinect": "KinectFaceDB", "lffd": "IST-EURECOM LFFD", "lfw_id": "LFW (identification)"}
DS_SHORT = {"kinect": "Kinect", "lffd": "LFFD", "lfw_id": "LFW"}

BRANCHES = ["agent_blur", "agent_lighting", "agent_occlusion"]
BRANCH_SHORT = {"agent_blur": "Blur", "agent_lighting": "Lighting", "agent_occlusion": "Occlusion"}


def use(dataset):
    """Activate a dataset and return masface.config."""
    from masface import config
    patch.activate(dataset)
    return config


def detect(detector, frame, degrade=None, desc="detect"):
    """Detect and align every image in ``frame``, optionally degrading it first."""
    from masface import pipeline
    return pipeline.run_detection(detector, frame, degrade=degrade, desc=desc)


# --- figure style -----------------------------------------------------------
COLORS = {
    "baseline": "#4c4c4c",
    "branch":   "#7f9fc4",
    "fusion":   "#1f5c9e",
    "accent":   "#c0522d",
    "faint":    "#c9c9c9",
}
DATASET_COLOR = {"kinect": "#1f5c9e", "lffd": "#c0522d", "lfw_id": "#3f8f5f"}


def apply_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
    })
    return plt


# --- stale absolute paths ---------------------------------------------------
# split.csv stores absolute image paths, recorded by whichever project root the
# split was built in. A copied or renamed project leaves every one of those paths
# pointing at the old tree, and cv2.imread then fails silently. Everything that
# reads pixels goes through resolve_image_path so the figures survive the move.
def _rebase(path):
    """Rewrite an absolute path onto the current ROOT, anchored at 'data'."""
    parts = Path(str(path).replace("\\", "/")).parts
    for i, part in enumerate(parts):
        if part.lower() == "data":
            return ROOT.joinpath(*parts[i:])
    return None


def resolve_image_path(row):
    """Best existing path for one split row, or None if the image is really gone.

    Tries, in order: the recorded path, that path rebased onto this project root,
    then the same two for ``source_path`` (present when the image cache
    redirected the split, as it does on LFFD).
    """
    candidates = []
    for col in ("path", "source_path"):
        value = row.get(col) if hasattr(row, "get") else None
        if value is None or (isinstance(value, float) and value != value):  # NaN
            continue
        candidates.append(Path(str(value)))
        rebased = _rebase(value)
        if rebased is not None:
            candidates.append(rebased)
    for c in candidates:
        if c.exists():
            return c
    return None


def save(fig, outdir, name, pdf=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = [outdir / f"{name}.png"]
    fig.savefig(paths[0])
    if pdf:
        paths.append(outdir / f"{name}.pdf")
        fig.savefig(paths[1])
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  wrote {', '.join(str(p.relative_to(ROOT)) for p in paths)}")
    return paths
