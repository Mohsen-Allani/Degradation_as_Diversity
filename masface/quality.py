"""Quality calibrator.

MagFace returns the length of the feature vector alongside the embedding, and
that length rises with how usable the face is, so it serves as a quality score
without a separate quality network. This module maps the raw length onto [0, 1]
so that the branches can be weighted against each other.

The calibrator is fitted on clean and degraded faces together. Clean gallery
magnitudes sit in a narrow band around 30, so a scale built from clean images
alone pins 83.4% of the degraded KinectFaceDB validation probes and 94.6% of the
LFFD ones to the floor, which reduces quality weighting to a multiplication by a
constant. Fitting on the pooled distribution leaves almost no probe at the floor
and restores an interquartile range of 0.43 and 0.44.

The map is logistic rather than percentile min-max because it is strictly
monotone and never saturates: a heavily degraded branch keeps a small non-zero
vote instead of being dropped from the fusion.
"""

import json
from pathlib import Path

import numpy as np

from . import config


# The only provenance the test-time calibrator may have: session-1 gallery
# magnitudes plus session-1 validation probes degraded at the selected
# severities. ``load()`` accepts these tags and refuses anything else, including
# files whose tag does not state which split the magnitudes came from.
FITTED_ON_SESSION1 = "session1:gallery+validation_degraded"
# LFW has no sessions, so the lfw_id pipeline holds out a disjoint pool of
# identities instead. Different mechanism, same guarantee: no test probe is seen.
FITTED_ON_HELDOUT = "heldout_identities:gallery+validation_degraded"
ALLOWED_FITTED_ON = frozenset({FITTED_ON_SESSION1, FITTED_ON_HELDOUT})
_TEST_MARKERS = ("test", "session2", "session-2", "session 2")


class QualityCalibrator:
    def __init__(self, center=None, scale=None, lo=None, hi=None,
                 mode="logistic", floor=0.01, fitted_on="unknown"):
        self.center, self.scale = center, scale
        self.lo, self.hi = lo, hi
        self.mode, self.floor = mode, floor
        self.fitted_on = fitted_on

    def fit(self, norms, fitted_on="clean+degraded"):
        """Centre on the median, set the slope from the inter-quartile range."""
        n = np.asarray(norms, dtype=float)
        n = n[np.isfinite(n) & (n > 0)]
        if n.size < 10:
            raise ValueError("need at least 10 feature norms to fit a calibrator")
        self.center = float(np.median(n))
        iqr = float(np.percentile(n, 75) - np.percentile(n, 25))
        self.scale = max(iqr / 2.0, 1e-3)
        self.lo, self.hi = float(np.percentile(n, 1)), float(np.percentile(n, 99))
        self.fitted_on = fitted_on
        return self

    def transform(self, norms):
        n = np.asarray(norms, dtype=float)
        if self.mode == "minmax":
            q = (n - self.lo) / (self.hi - self.lo + 1e-9)
        else:
            q = 1.0 / (1.0 + np.exp(-(n - self.center) / self.scale))
        return np.clip(q, self.floor, 1.0)

    def health(self, norms):
        """Floor share, saturation and spread of the mapped scores."""
        q = self.transform(norms)
        return {
            "at floor": float((q <= self.floor + 1e-9).mean()),
            "saturated": float((q >= 0.98).mean()),
            "spread (IQR)": float(np.percentile(q, 75) - np.percentile(q, 25)),
            "median": float(np.median(q)),
        }

    def describe(self):
        return {"centre": round(self.center, 3), "slope": round(self.scale, 3),
                "fitted on": self.fitted_on}

    def save(self, path=None):
        path = Path(path or config.ARTIFACTS_DIR / "quality_calibrator.json")
        path.write_text(json.dumps({
            "center": self.center, "scale": self.scale, "lo": self.lo, "hi": self.hi,
            "mode": self.mode, "floor": self.floor, "fitted_on": self.fitted_on}))
        return path

    @classmethod
    def load(cls, path=None):
        path = Path(path or config.ARTIFACTS_DIR / "quality_calibrator.json")
        d = json.loads(Path(path).read_text())
        refit = ("Re-run the branch step for this dataset (notebook 01, or "
                 "scripts/fit_calibrator.py --dataset <ds>) to refit it on "
                 "session-1 data.")
        if "center" not in d:
            raise RuntimeError(f"Stale quality_calibrator.json. {refit}")
        tag = str(d.get("fitted_on", "clean"))
        if tag == "clean" or "clean_only" in tag:
            raise RuntimeError(
                "quality_calibrator.json was fitted on clean faces only. More than "
                "half of all degraded probes would be pinned to the quality floor "
                f"and the weighting would do nothing. {refit}")
        low = tag.lower()
        if any(m in low for m in _TEST_MARKERS):
            raise RuntimeError(
                f"quality_calibrator.json is fitted on test data (fitted_on={tag!r}). "
                "The test-time calibrator must be frozen before the test split is "
                f"touched. {refit}")
        if tag not in ALLOWED_FITTED_ON:
            raise RuntimeError(
                f"quality_calibrator.json has unrecognised provenance (fitted_on={tag!r}); "
                f"expected one of {sorted(ALLOWED_FITTED_ON)}. A tag that does not state "
                "which split the degraded magnitudes came from is not accepted. "
                f"{refit}")
        return cls(**d)
