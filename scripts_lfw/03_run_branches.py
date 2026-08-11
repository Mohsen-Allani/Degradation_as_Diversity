"""Step 3 — clean baseline and the three degraded branches on the LFW test split.

    python scripts_lfw/03_run_branches.py
    python scripts_lfw/03_run_branches.py --only agent_blur
    python scripts_lfw/03_run_branches.py --force

Writes results/lfw_id/{baseline,agent_blur,agent_lighting,agent_occlusion}/results.npz
in exactly the schema notebooks 02-05 produce, so masface.fusion and
masface.metrics consume them without modification.

The clean pass cached by step 1 is reused for the templates and the baseline, so
this script only pays GPU time for the three degraded passes.
"""

import argparse

import numpy as np
import pandas as pd

from _common import ROOT, use, detect, BRANCHES


def cached_clean(split, cache):
    """Return (emb, norm, detected) aligned with ``split`` row order."""
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not found — run scripts_lfw/01_build_split.py first")
    z = np.load(cache, allow_pickle=True)
    index = {int(s): i for i, s in enumerate(z["sample_id"])}
    rows = [index[int(s)] for s in split.sample_id]
    return z["emb"][rows], z["norm"][rows], z["detected"][rows].astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=["baseline"] + BRANCHES)
    ap.add_argument("--force", action="store_true", help="recompute even if results exist")
    args = ap.parse_args()

    config = use("lfw_id")
    from masface import data, degradation, metrics, pipeline, quality, results
    from masface.detection import Detector
    from masface.recognition import MagFaceEmbedder
    from masface import runtime

    print(f"dataset  : {config.DATASET}")
    print(f"severities: {config.AGENTS_SOURCE}")
    for n, a in config.AGENTS.items():
        print(f"  {n:16s} {a['family']:13s} severity {a['severity']:.2f}")

    split = data.load_split()
    gallery = split[split.role == "gallery"].reset_index(drop=True)
    probes = split[split.role == "probe"].reset_index(drop=True)
    labels = data.gallery_label_order(split)
    probe_labels = probes.identity.to_numpy()
    print(f"\n{len(labels)} identities | {len(gallery)} gallery | {len(probes)} probes")

    gal_emb, gal_norm, gal_det = cached_clean(gallery, config.ARTIFACTS_DIR / "clean_pass.npz")
    prb_emb, prb_norm, prb_det = cached_clean(probes, config.ARTIFACTS_DIR / "clean_pass.npz")

    templates = pipeline.build_templates(gallery, gal_emb, gal_det, labels)
    pipeline.save_templates(templates, labels)
    print(f"templates: {templates.shape} | gallery detection {gal_det.mean():.4f}")

    wanted = args.only or (["baseline"] + BRANCHES)
    detector = embedder = None

    # --- quality calibrator -------------------------------------------------
    # Must be fitted on the distribution it will be used on: clean faces AND
    # faces degraded by each branch profile. Fitting on clean norms alone pins
    # most degraded probes to the quality floor (see masface/quality.py).
    #
    # It must also be frozen before the test split is read. This used to draw its
    # degraded magnitudes from balanced_sample(split, ...) — that is the TEST
    # split, the same leak notebook 01 had. The held-out validation identities
    # written by 01_build_split.py are disjoint from the test identities, so the
    # magnitudes come from there instead.
    calib_path = config.ARTIFACTS_DIR / "quality_calibrator.json"
    if calib_path.exists() and not args.force:
        calib = quality.QualityCalibrator.load()
        print(f"calibrator: loaded ({calib.describe()})")
    else:
        from masface import calibration
        val_path = config.ARTIFACTS_DIR / "split_validation.csv"
        if not val_path.exists():
            raise FileNotFoundError(
                f"{val_path} is missing — run scripts_lfw/01_build_split.py first. "
                "The calibrator is fitted on the held-out validation identities and "
                "cannot fall back to the test split.")
        val_split = pd.read_csv(val_path, dtype={"identity": str, "role": str})
        val_split["path"] = [data.rebase_path(p) for p in val_split["path"]]
        detector, embedder = Detector(), MagFaceEmbedder()
        norms, meta = calibration.collect_session1_norms(
            detector, embedder, validation_split=val_split,
            fitted_on=quality.FITTED_ON_HELDOUT)
        calib, clean_only = calibration.fit(norms, fitted_on=quality.FITTED_ON_HELDOUT)
        print(f"calibrator: fitted on {meta['n_gallery']} held-out gallery + "
              f"{len(BRANCHES)} x {meta['n_validation_probes']} degraded validation "
              f"probes ({calib.describe()})")
        print(calibration.diagnostics(norms, calib, clean_only).to_string(index=False))

    try:
        for name in wanted:
            out = config.RESULTS_DIR / name / "results.npz"
            if out.exists() and not args.force:
                print(f"{name}: exists, skipping (use --force to redo)")
                continue

            if name == "baseline":
                sim = prb_emb @ templates.T
                sim[~prb_det] = -1.0
                q = calib.transform(prb_norm)
                q[~prb_det] = 0.0
                det, extra = prb_det, {"family": "none", "severity": 0.0}
            else:
                if detector is None:
                    detector, embedder = Detector(), MagFaceEmbedder()
                spec = config.AGENTS[name]
                deg = degradation.agent_degrader(name)
                aligned, det, _ = detect(detector, probes, degrade=deg, desc=name)
                emb, norm = pipeline.embed_frame(embedder, aligned, det, desc="embed")
                sim = emb @ templates.T
                sim[~det] = -1.0
                q = calib.transform(norm)
                q[~det] = 0.0
                extra = {"family": spec["family"], "severity": spec["severity"],
                         "seed": spec["seed"]}

            results.save_agent_results(
                name, probe_ids=probes.sample_id.to_numpy(), probe_labels=probe_labels,
                gallery_labels=np.asarray(labels), detected=np.asarray(det),
                quality=q, norm=(prb_norm if name == "baseline" else norm),
                sim=sim, extra=extra)
            s, _ = metrics.evaluate(name, sim, probe_labels, np.asarray(labels), usable=det)
            print(f"{name}: rank-1 {s['rank-1']:.4f} | rank-5 {s['rank-5']:.4f} | "
                  f"detection {np.mean(det):.4f} | errors {s['errors']}")
    finally:
        if detector is not None:
            runtime.finish(detector, embedder, shutdown=False, verbose=False)

    print(f"\nresults in {config.RESULTS_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
