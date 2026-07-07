"""Session-1-only fitting of the test-time quality calibrator.

The calibrator maps a MagFace feature magnitude onto [0, 1]. It has to see
degraded faces to be useful: fitted on clean gallery magnitudes alone it pins
most degraded probes to its floor, and quality weighting becomes a multiplication
by a constant (see ``masface.quality``).

Every magnitude it is fitted on comes from session 1, so that no fitted object
has seen the test split:

* the clean gallery magnitudes, which are session-1 enrolment images by protocol;
* the validation probes (the other session-1 variations, via
  ``data.build_validation_split``) degraded by each branch at that branch's
  selected severity and seed.

The magnitudes are cached per dataset, so refitting and the diagnostics derived
from the fit need no GPU after the first pass.

The cached severity-selection runs are not reused: that sweep degrades every pass
with ``seed=7`` for all families, while the branches use seeds 1, 2 and 3. Same
severities, different pixels, so the magnitudes do not transfer.
"""

import json

import numpy as np

from . import config, quality

CACHE_NAME = "session1_calibration_norms.npz"
FITTED_ON = quality.FITTED_ON_SESSION1


def cache_path(dataset=None):
    d = config.ROOT / "artifacts" / (dataset or config.DATASET)
    return d / CACHE_NAME


def collect_session1_norms(detector, embedder, force=False, verbose=True,
                           validation_split=None, fitted_on=None):
    """Feature magnitudes of held-out data only, cached per dataset.

    Returns ``{"gallery": (Ng,), "<branch>": (Nv,), ...}`` of magnitudes for
    detected faces only, plus a ``meta`` dict recording which severity and seed
    each branch array was produced with.

    ``validation_split`` overrides the session-1 validation split, for datasets
    that hold data out differently. LFW has no sessions, so the ``lfw_id``
    pipeline holds out a disjoint pool of identities and passes that split here
    with ``fitted_on=quality.FITTED_ON_HELDOUT``. Either way, the calibrator
    never sees a test probe.
    """
    from . import data, degradation, imagecache, pipeline

    fitted_on = fitted_on or FITTED_ON
    path = cache_path()
    spec_now = {n: {"family": s["family"], "severity": float(s["severity"]),
                    "seed": int(s["seed"])}
                for n, s in config.AGENTS.items()}

    if path.exists() and not force:
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        if meta.get("branches") == spec_now:
            if verbose:
                print(f"calibration norms: loaded {path.name} "
                      f"(gallery {z['gallery'].size}, "
                      f"{len(spec_now)} branches x {z[list(spec_now)[0]].size})")
            return {k: z[k] for k in z.files if k != "meta"}, meta
        if verbose:
            print("calibration norms: cached branches differ from config.AGENTS, recomputing")

    split = validation_split if validation_split is not None else data.build_validation_split()
    if "session" in split.columns and validation_split is None:
        assert (split["session"] == 1).all(), "validation split leaked non-session-1 images"
    imagecache.build_cache(split, desc="cache (validation)")
    split = imagecache.redirect_split(split)

    gallery = split[split.role == "gallery"].reset_index(drop=True)
    probes = split[split.role == "probe"].reset_index(drop=True)
    if config.DATASET == "lffd" and validation_split is None:
        # The identity-balanced subsample the severities were selected on
        # (VAL_PER_ID = 10, seed 42): 1,000 of the 1,900 non-neutral session-1
        # probes. Reused so that the calibrator and the severities are fitted on
        # the same validation images.
        probes = data.balanced_sample(split, per_id=10)

    out = {}
    aligned, det, _ = pipeline.run_detection(detector, gallery, desc="gallery detect")
    _, gal_norm = pipeline.embed_frame(embedder, aligned, det, desc="gallery embed")
    out["gallery"] = gal_norm[det]

    for name in config.AGENTS:
        degrade = degradation.agent_degrader(name)
        aligned, det, _ = pipeline.run_detection(
            detector, probes, degrade=degrade, desc=f"calibrate {name}")
        _, n = pipeline.embed_frame(embedder, aligned, det, desc="embed")
        out[name] = n[det]

    meta = {"dataset": config.DATASET,
            "fitted_on": fitted_on,
            "n_gallery": int(out["gallery"].size),
            "n_validation_probes": int(len(probes)),
            "branches": spec_now}
    np.savez_compressed(path, meta=json.dumps(meta), **out)
    if verbose:
        print(f"calibration norms: wrote {path}")
    return out, meta


def pools(norms):
    """(clean gallery, degraded validation, everything) magnitude pools."""
    gal = np.asarray(norms["gallery"], dtype=float)
    deg = np.concatenate([np.asarray(v, dtype=float)
                          for k, v in norms.items() if k != "gallery"])
    return gal, deg, np.concatenate([gal, deg])


def fit(norms, save=True, fitted_on=None):
    """Fit the test-time calibrator on held-out magnitudes. Returns (calib, clean_only)."""
    gal, _, pool = pools(norms)
    clean_only = quality.QualityCalibrator().fit(gal, fitted_on="session1:gallery_clean_only")
    calib = quality.QualityCalibrator().fit(pool, fitted_on=fitted_on or FITTED_ON)
    if save:
        calib.save()
    return calib, clean_only


def diagnostics(norms, calib=None, clean_only=None):
    """Calibrator diagnostics (paper Sect. 3.2), measured on session-1 data.

    ``floor share`` is the fraction of degraded magnitudes mapped onto the floor
    and ``IQR of q`` the inter-quartile range of the mapped scores: together they
    say whether the scale has dynamic range where it matters. Both are reported
    over the degraded validation probes and over the clean + degraded pool.
    """
    import pandas as pd

    if calib is None or clean_only is None:
        calib, clean_only = fit(norms, save=False)
    gal, deg, pool = pools(norms)

    def row(label, cal):
        q_deg, q_pool = cal.transform(deg), cal.transform(pool)
        at_floor = lambda q: float((q <= cal.floor + 1e-9).mean())
        iqr = lambda q: float(np.percentile(q, 75) - np.percentile(q, 25))
        return {"fit": label,
                "centre": float(cal.center), "slope": float(cal.scale),
                "floor share (degraded)": at_floor(q_deg),
                "IQR of q (degraded)": iqr(q_deg),
                "floor share (pooled)": at_floor(q_pool),
                "IQR of q (pooled)": iqr(q_pool),
                "median q (degraded)": float(np.median(q_deg))}

    return pd.DataFrame([row("clean only (session-1 gallery)", clean_only),
                         row("clean + degraded (session-1, used at test)", calib)])


def load_norms(dataset=None):
    """Cached session-1 magnitudes for ``dataset``, without touching the GPU."""
    path = cache_path(dataset)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run notebook 01 (or scripts/fit_calibrator.py) "
            f"for dataset {dataset or config.DATASET} to produce it.")
    z = np.load(path, allow_pickle=True)
    return ({k: z[k] for k in z.files if k != "meta"},
            json.loads(str(z["meta"])))
