"""Project paths, constants and runtime device selection.

A single ``DATASET`` switch selects which database the pipeline runs on.
Everything that differs between databases (image paths, the gallery/probe
protocol, the artifact and result directories, the degradation geometry) is
derived from it here, so no caller needs to know which one is active.

All paths are relative to the repository root, which is the parent of this
package.
"""

import os
from pathlib import Path

from ._env import NUM_THREADS  # noqa: F401  (re-exported for reporting)

# --- Dataset selection ---
# Every experiment runs per dataset. The active dataset comes from the
# MASFACE_DATASET environment variable, so one set of notebooks and scripts
# serves both databases.
DATASET = os.environ.get("MASFACE_DATASET", "kinect")   # "kinect" | "lffd"

# --- Paths (project root = parent of this package) ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
MAGFACE_WEIGHTS = MODELS_DIR / "magface_iresnet100_ms1mv2.pth"

# LFW (backbone sanity check only: standard 6,000-pair verification protocol)
LFW_DIR = DATA_DIR / "lfw"
LFW_IMAGES = LFW_DIR / "lfw"
LFW_PAIRS = LFW_DIR / "pairs.csv"

# KinectFaceDB (EURECOM): 52 subjects x 2 sessions x 9 variations, 256x256 RGB BMP
KINECT_ROOT = DATA_DIR / "Kinect_Face_Database"

# IST-EURECOM LFFD (light field): 100 subjects x 2 sessions x 20 variations, large
# RGB BMP renders. Train/Test folders are sessions 1/2; the 3-letter filename is
# the variation (NFF = neutral frontal face, used for enrolment).
LFFD_ROOT = DATA_DIR / "LFFD_Database"

# Artifacts and results are namespaced per dataset so runs never overwrite each
# other's split, templates, calibrator or per-branch results.
ARTIFACTS_DIR = ROOT / "artifacts" / DATASET   # shared split + quality calibrator
RESULTS_DIR = ROOT / "results" / DATASET       # per-branch results (shared schema)

for _d in (MODELS_DIR, ARTIFACTS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Dataset split (shared across all notebooks) ---
RANDOM_SEED = 42

# Kinect protocol: single-sample enrolment on the frontal Neutral face (session 1),
# all nine session-2 variations used as probes (the full uncontrolled test set).
KINECT_GALLERY_VARIATIONS = ["Neutral"]
KINECT_PROBE_VARIATIONS = [
    "Neutral", "Smile", "OpenMouth", "LightOn", "OcclusionEyes",
    "OcclusionMouth", "OcclusionPaper", "LeftProfile", "RightProfile",
]

# LFFD protocol: single-sample enrolment on the neutral frontal face (session 1),
# all session-2 variations used as probes. Variation codes: NFF neutral; AEC/AMO
# eyes-closed/mouth-open; EAF/EHF/ESF angry/happy/surprise; IHI/ILI bright/dark;
# OEH/OMH/OFM/OFG/OFS/OFH hand/mask/glasses/sunglasses/hat occlusions;
# PHL/PHR/PPL/PPR half & full profiles; PDL/PUL looking down/up.
LFFD_GALLERY_VARIATIONS = ["NFF"]
LFFD_PROBE_VARIATIONS = [
    "NFF", "AEC", "AMO", "EAF", "EHF", "ESF", "IHI", "ILI",
    "OEH", "OFG", "OFH", "OFM", "OFS", "OMH",
    "PDL", "PHL", "PHR", "PPL", "PPR", "PUL",
]

# --- Image cache and I/O ---
# LFFD renders are ~8.5 MB BMPs (~34 GB total), so reading them dominates every
# pass. The cache holds a downscaled PNG copy of any image wider than
# CACHE_MAX_SIDE; smaller images are used in place. Downscaling costs nothing
# here because SCRFD detects on a 640x640 resize and MagFace reads a 112x112
# crop. Set MASFACE_CACHE_DIR to put the cache on a faster disk.
CACHE_MAX_SIDE = 1024
CACHE_DIR = Path(os.environ.get("MASFACE_CACHE_DIR", str(DATA_DIR / "_cache")))
CACHE_PNG_LEVEL = 1                      # 0-9; low = faster write and faster decode

# run_detection reads and degrades ahead of the detector on worker threads, so
# disk latency overlaps GPU inference instead of serialising in front of it.
IO_WORKERS = min(8, max(2, (os.cpu_count() or 4) // 2))
PREFETCH = 8                             # images held in flight; bounds memory use

# --- Face pipeline ---
IMAGE_SIZE = 112                         # aligned crop size expected by MagFace
DET_SIZE = (640, 640)                    # SCRFD detection input size
EMBEDDING_SIZE = 512

# --- Branches ---------------------------------------------------------------
# Each branch is one degradation family at one severity. Severities are selected
# per dataset on the session-1 validation split, never on the session-2 test
# probes, and saved to
#     results/<dataset>/stress_validation/selected_agents.json
# A missing selection is an error: the severities differ per database
# (KinectFaceDB 0.7 / 0.7 / 0.9, LFFD 0.6 / 1.0 / 1.0) and are not guessable.
#
# The three families fail differently: blur removes fine detail everywhere,
# lighting distorts contrast globally, occlusion destroys one region and leaves
# the rest intact. Disjoint errors are what fusion can recover.
#
# ``agent_*`` is the on-disk identifier, kept so that saved results stay
# readable; the paper calls these the three branches.
_AGENT_TITLES = {
    "agent_blur":      "Branch 1 — blur",
    "agent_lighting":  "Branch 2 — lighting and sensor noise",
    "agent_occlusion": "Branch 3 — occlusion",
}


def _load_agents(dataset):
    """Branch specs for ``dataset``, read from the validation selection."""
    path = ROOT / "results" / dataset / "stress_validation" / "selected_agents.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No severity selection for dataset {dataset!r}: {path} is missing. "
            "Severities are chosen on the session-1 validation split by notebook 08 "
            "and are not guessable — run\n"
            f"    python scripts/run_all.py --dataset {dataset} --only 08\n"
            "(or notebooks/08_stress_test_validation.ipynb) before any other step.")
    import json
    sel = json.loads(path.read_text(encoding="utf-8"))["agents"]
    agents = {n: {**spec, "title": _AGENT_TITLES.get(n, n)} for n, spec in sel.items()}
    return agents, "validation (notebook 08)"


AGENTS, AGENTS_SOURCE = _load_agents(DATASET)
AGENT_NAMES = list(AGENTS)

# Images per identity used when fitting the quality calibrator on degraded faces
# as well as clean ones. Small on purpose: it only has to cover the range of
# feature magnitudes the branches produce.
CALIBRATION_PER_ID = 2

# --- Degradation geometry (dataset-dependent) ---
# The occlusion branch draws one black band over the source image before
# detection, so the band is anchored as a fraction of image height. KinectFaceDB
# and LFFD frame the face the same way (eyes ~0.5h, mouth ~0.67h) and share these
# anchors. Covering only the upper or the lower zone keeps eyes, nose and mouth
# from being hidden together.
_OCCLUSION = {
    "kinect":   {"upper_y0": 0.28, "lower_y1": 0.80},
    "lffd":     {"upper_y0": 0.28, "lower_y1": 0.80},
}
OCCLUSION = _OCCLUSION[DATASET]


def set_dataset(name):
    """Switch the active dataset and re-derive everything that depends on it.

    Must be called before any split, template or degradation work.
    """
    global DATASET, OCCLUSION, ARTIFACTS_DIR, RESULTS_DIR
    global AGENTS, AGENTS_SOURCE, AGENT_NAMES
    if name not in _OCCLUSION:
        raise ValueError(f"unknown dataset {name!r} (expected one of {list(_OCCLUSION)})")
    DATASET = name
    OCCLUSION = _OCCLUSION[name]
    ARTIFACTS_DIR = ROOT / "artifacts" / name
    RESULTS_DIR = ROOT / "results" / name
    AGENTS, AGENTS_SOURCE = _load_agents(name)
    AGENT_NAMES = list(AGENTS)
    for _d in (ARTIFACTS_DIR, RESULTS_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    return name


# --- Runtime ---
# ONNXRuntime's CUDA defaults assume a large dedicated GPU. On a small card shared
# with PyTorch they cause a long startup stall (EXHAUSTIVE convolution benchmarks)
# and let SCRFD reserve memory MagFace then needs. Capping the memory limit, the
# arena growth and the algorithm search costs a few percent of detection speed and
# avoids both. Raise MASFACE_ORT_MEM_MB on a bigger GPU; the default is sized for
# roughly 4 GB of VRAM.
ORT_GPU_MEM_LIMIT = int(os.environ.get("MASFACE_ORT_MEM_MB", "1100")) * 1024 * 1024
ORT_CUDA_OPTIONS = {
    "device_id": 0,
    "gpu_mem_limit": ORT_GPU_MEM_LIMIT,
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
    "do_copy_in_default_stream": 1,
}


def get_provider_options(providers=None):
    """Per-provider options aligned with ``get_providers()``."""
    providers = providers or get_providers()
    return [ORT_CUDA_OPTIONS if p == "CUDAExecutionProvider" else {} for p in providers]


def get_providers():
    """ONNXRuntime providers for SCRFD, GPU first if available."""
    import onnxruntime as ort
    order = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    avail = ort.get_available_providers()
    return [p for p in order if p in avail]


def get_ctx_id():
    """InsightFace ctx_id: 0 for GPU, -1 for CPU."""
    import torch
    return 0 if torch.cuda.is_available() else -1


def get_torch_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_report():
    """Print GPU visibility for both halves of the pipeline (torch + onnxruntime)."""
    import torch, onnxruntime as ort
    torch_cuda = torch.cuda.is_available()
    providers = ort.get_available_providers()
    ort_cuda = "CUDAExecutionProvider" in providers
    print("torch CUDA      :", torch_cuda,
          f"({torch.cuda.get_device_name(0)})" if torch_cuda else "")
    print("onnxruntime CUDA:", ort_cuda, "| providers:", providers)
    print(f"threads         : {NUM_THREADS} | io workers: {IO_WORKERS} | prefetch: {PREFETCH}")
    print(f"image cache     : max side {CACHE_MAX_SIDE}px | {CACHE_DIR}")
    if torch_cuda and not ort_cuda:
        print("WARNING: torch sees the GPU but onnxruntime does not; SCRFD will run on CPU.\n"
              "         Install onnxruntime-gpu matching your CUDA version.")
    return {"torch_cuda": torch_cuda, "ort_cuda": ort_cuda}
