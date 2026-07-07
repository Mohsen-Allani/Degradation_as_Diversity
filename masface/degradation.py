"""Degradation operators, parameterised by a single severity knob.

Every family maps severity s in [0, 1] onto a physical strength, so severities
are comparable across families and can be selected by the validation sweep.
s = 0 leaves the image untouched; s = 1 is the strongest setting that still
leaves a recognisable face.

Two properties this module enforces:

1. Degradation is applied to the full frame before detection, so a degradation
   that destroys the face is recorded as a detection failure rather than skipped.
2. Strength is relative to image height, not in absolute pixels. A 6 px blur is
   severe on a 256 px KinectFaceDB frame and invisible on a 1024 px LFFD render,
   which would make the two databases different experiments.

Randomness is keyed by (sample_id, severity, branch seed), so rebuilding a branch
gives byte-identical images regardless of thread scheduling.
"""

import zlib

import numpy as np
import cv2

from . import config, _env

_env.configure_cv2()

# Reference height the severity scale is defined against. Strength is rescaled to
# each image's own height so difficulty is comparable across the two datasets.
REF_HEIGHT = 256.0


def make_rng(sample_id, severity, seed=0):
    """Deterministic RNG for one (probe, severity, seed) combination."""
    return np.random.default_rng(zlib.crc32(f"{sample_id}|{severity:.4f}|{seed}".encode()))


def _scale(img):
    return img.shape[0] / REF_HEIGHT


# --- families ---------------------------------------------------------------
def blur(img, s, rng):
    """Out-of-focus / motion-smeared camera. s=1 is a 6 px sigma at 256 px height."""
    sigma = 6.0 * s * rng.uniform(0.85, 1.15) * _scale(img)
    if sigma < 0.3:
        return img.copy()
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)


def illumination(img, s, rng):
    """Lighting and sensor noise: a gamma shift in either direction, then grain."""
    gamma = 1.0 + 1.8 * s * rng.uniform(0.85, 1.15)
    if rng.random() < 0.5:
        gamma = 1.0 / gamma
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
    out = cv2.LUT(img, lut).astype(np.float32)
    out += rng.standard_normal(out.shape, dtype=np.float32) * (25.0 * s)
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def occlusion(img, s, rng):
    """A band hiding the eyes or the mouth. Only ever one of the two, never both."""
    h = img.shape[0]
    band = int(h * 0.22 * s * rng.uniform(0.9, 1.1))
    if band < 2:
        return img.copy()
    upper = rng.random() < 0.5
    y0 = int(h * config.OCCLUSION["upper_y0"]) if upper else \
        max(0, int(h * config.OCCLUSION["lower_y1"]) - band)
    out = img.copy()
    out[y0:y0 + band] = 0
    return out


def resolution(img, s, rng):
    """Subject far from the camera: downscale then upscale back."""
    f = 1.0 + 5.0 * s * rng.uniform(0.9, 1.1)
    if f < 1.1:
        return img.copy()
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def compression(img, s, rng):
    """Aggressive JPEG re-encoding, as on a low-bandwidth link."""
    q = int(np.clip(round(95 - 87 * s * rng.uniform(0.95, 1.05)), 5, 95))
    if q >= 94:
        return img.copy()
    _, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


FAMILIES = {
    "blur": blur,
    "illumination": illumination,
    "occlusion": occlusion,
    "resolution": resolution,
    "compression": compression,
}

# Short description of each family, reused in the reports and notebooks.
FAMILY_TEXT = {
    "blur": "camera out of focus or subject motion",
    "illumination": "light too harsh or too dim, with sensor noise",
    "occlusion": "part of the face hidden by a hand, mask or hat",
    "resolution": "subject far from the camera, so the face covers few pixels",
    "compression": "heavy JPEG compression, as on a low-bandwidth link",
}


# --- branches ---------------------------------------------------------------
def make_degrader(family, severity, seed=0):
    """Return the (image, sample_id) -> image callable that defines one branch."""
    fn = FAMILIES[family]

    def degrade(img, sample_id):
        return fn(img, severity, make_rng(sample_id, severity, seed))

    return degrade


def agent_degrader(name):
    """Build the degrader for a branch declared in ``config.AGENTS``."""
    spec = config.AGENTS[name]
    return make_degrader(spec["family"], spec["severity"], spec["seed"])
