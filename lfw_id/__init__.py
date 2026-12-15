"""LFW as a closed-set identification benchmark.

Adds LFW as a third dataset without modifying ``masface/``: the dataset is
patched onto ``masface.config`` at runtime, so detection, degradation, pipeline,
fusion and metrics are reused unchanged.

Artifacts land in ``artifacts/lfw_id/`` and results in ``results/lfw_id/``.
"""

from .patch import DATASET_NAME, activate  # noqa: F401
from . import scan  # noqa: F401
