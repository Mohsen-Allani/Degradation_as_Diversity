"""masface - shared building blocks for the multi-branch face recognition pipeline.

Submodules are imported explicitly (e.g. ``from masface import config, data``) so
that lightweight callers do not pull in torch or insightface.
"""

from . import _env  # noqa: F401  (sets OpenMP/thread guards before heavy imports)

__version__ = "0.1.0"
