"""Runtime environment guards.

Must be imported before torch / onnxruntime / cv2. On Windows those wheels each
ship their own OpenMP runtime (libiomp5md.dll); loading two into one process
aborts it. ``KMP_DUPLICATE_LIB_OK`` is the variable that prevents that abort.

Thread counts default to half the visible cores, because OpenCV's resize / blur /
noise kernels are the dominant cost when degrading multi-megapixel LFFD frames.
Set ``MASFACE_NUM_THREADS=1`` before importing masface to force single-threaded
operation if the OpenMP conflict ever resurfaces.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_requested = os.environ.get("MASFACE_NUM_THREADS", "0")
try:
    _n = int(_requested)
except ValueError:
    _n = 0
if _n <= 0:
    _n = max(1, (os.cpu_count() or 4) // 2)

NUM_THREADS = _n

os.environ.setdefault("OMP_NUM_THREADS", str(NUM_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(NUM_THREADS))


def configure_cv2():
    """Let OpenCV use the same thread budget."""
    import cv2
    cv2.setNumThreads(NUM_THREADS)
    return NUM_THREADS
