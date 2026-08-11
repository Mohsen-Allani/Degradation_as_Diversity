"""Register ``lfw_id`` as an active dataset at runtime.

``masface.config.set_dataset`` accepts only "kinect" and "lffd". Rather than
change it, this module assigns the same attributes ``set_dataset`` assigns, so
the rest of the package behaves as it does for the other two datasets.

Every consumer reads ``config.OCCLUSION``, ``config.ARTIFACTS_DIR``,
``config.RESULTS_DIR`` and ``config.AGENTS`` at call time, so patching the module
object is sufficient. ``activate()`` must be called before any split, template or
degradation work.
"""

import json
import sys
from pathlib import Path

# Importing this package puts the project root on sys.path, which is what lets
# scripts_lfw/*.py import masface without being installed.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from masface import config  # noqa: E402

DATASET_NAME = "lfw_id"

# --- Where LFW lives --------------------------------------------------------
# Reuses the LFW folder already configured for the verification notebook, so no
# second copy of the images is needed.
LFW_IMAGE_ROOT = config.LFW_IMAGES

# --- Occlusion geometry -----------------------------------------------------
# LFW (funneled) is aligned, so the face sits higher in the frame than in the raw
# Kinect/LFFD captures: eyes near 0.42h against their 0.28/0.80 anchors, which
# would put the upper band on the forehead and the lower one on the neck. These
# anchors keep the upper band on the eyes and the lower one on the mouth.
LFW_OCCLUSION = {"upper_y0": 0.30, "lower_y1": 0.72}

# No fallback severities: they come from the validation selection, or the run
# stops. ``agent_*`` is the on-disk identifier, kept so that saved results stay
# readable; the paper calls these the three branches.
_AGENT_TITLES = {
    "agent_blur":      "Branch 1 — blur",
    "agent_lighting":  "Branch 2 — lighting and sensor noise",
    "agent_occlusion": "Branch 3 — occlusion",
}


def _load_agents(dataset):
    path = config.ROOT / "results" / dataset / "stress_validation" / "selected_agents.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No severity selection for dataset {dataset!r}: {path} is missing. "
            "Run scripts_lfw/02_select_severities.py first.")
    sel = json.loads(path.read_text(encoding="utf-8"))["agents"]
    return ({n: {**spec, "title": _AGENT_TITLES.get(n, n)} for n, spec in sel.items()},
            "validation (scripts_lfw/02_select_severities.py)")


def activate(dataset=DATASET_NAME):
    """Point masface at ``lfw_id`` (or hand control back to kinect/lffd).

    Returns the active dataset name.
    """
    if dataset != DATASET_NAME:
        return config.set_dataset(dataset)

    config.DATASET = DATASET_NAME
    config.OCCLUSION = LFW_OCCLUSION
    config.ARTIFACTS_DIR = config.ROOT / "artifacts" / DATASET_NAME
    config.RESULTS_DIR = config.ROOT / "results" / DATASET_NAME
    config.AGENTS, config.AGENTS_SOURCE = _load_agents(DATASET_NAME)
    config.AGENT_NAMES = list(config.AGENTS)
    for d in (config.ARTIFACTS_DIR, config.RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return DATASET_NAME
