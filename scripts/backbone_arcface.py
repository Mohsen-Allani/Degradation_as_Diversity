"""Repeat the experiment with a second recogniser (ArcFace), everything else fixed.

Replaces MagFace iResNet100 with the ArcFace recogniser shipped in InsightFace
``buffalo_l`` (``w600k_r50.onnx``). Same detector, degradation operators,
severities, gallery/probe protocol and fusion code. The severities are not
reselected: the question is whether the result survives a change of backbone, not
whether a better configuration exists for this one.

ArcFace has no quality signal, since its feature magnitude is not trained to
track usability the way MagFace's is, so the quality-weighted rules are skipped.
The rules reported are those that need no quality: clean reference, the three
branches, equal vote, median vote, max confidence, z-norm equal and Borda.

    python scripts/backbone_arcface.py --dataset kinect
    python scripts/backbone_arcface.py --report

Runs go to results/<dataset>/arcface/<run>/.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BRANCHES = ["agent_blur", "agent_lighting", "agent_occlusion"]
# ArcFace shares the ONNXRuntime arena with SCRFD, capped at ~1.1 GB (see
# config.ORT_GPU_MEM_LIMIT). At the pipeline's default batch of 64 its first
# convolution requests 925 MB in one allocation and the session fails; 16 fits.
EMBED_BATCH = 16
RULES = ["equal vote", "median vote", "max confidence", "z-norm equal", "borda rank"]
MODEL = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"
N_BOOT = 2000


class ArcFaceEmbedder:
    """Wraps InsightFace's ArcFaceONNX, so the preprocessing is the official one."""

    def __init__(self, path=MODEL):
        from insightface.model_zoo import get_model
        from masface import config
        if not Path(path).exists():
            raise FileNotFoundError(
                f"{path} not found. It ships with the InsightFace buffalo_l pack, "
                "which the detector already uses; download it by running any "
                "FaceAnalysis(name='buffalo_l') once.")
        self.model = get_model(str(path),
                               providers=config.get_providers(),
                               provider_options=config.get_provider_options())
        self.model.prepare(ctx_id=config.get_ctx_id())

    def embed_batch(self, aligned_list):
        """Return (unit_embeddings[N, D], feature_norms[N]), matching MagFaceEmbedder."""
        feats = self.model.get_feat(list(aligned_list))
        norms = np.linalg.norm(feats, axis=1)
        return feats / (norms[:, None] + 1e-9), norms


def run_dataset(dataset, force=False):
    os.environ["MASFACE_DATASET"] = dataset
    # torch must be imported before any onnxruntime CUDA session exists: ORT loads
    # its own cuDNN, after which torch's DLL load fails (WinError 127 on Windows).
    # Other scripts get this ordering from importing MagFaceEmbedder; this one
    # does not use MagFace.
    import torch  # noqa: F401
    from masface import (config, data, degradation, metrics, pipeline, results, runtime)
    from masface.detection import Detector

    config.set_dataset(dataset)
    split = data.load_split()
    labels = data.gallery_label_order(split)
    gallery = split[split.role == "gallery"].reset_index(drop=True)
    probes = split[split.role == "probe"].reset_index(drop=True)
    probe_labels = probes.identity.to_numpy()

    wanted = ["baseline"] + BRANCHES
    pending = [w for w in wanted
            if force or not (config.RESULTS_DIR / "arcface" / w / "results.npz").exists()]
    if not pending:
        print(f"[{dataset}] all ArcFace runs present")
        return

    detector, embedder = Detector(), ArcFaceEmbedder()
    print(f"[{dataset}] ArcFace w600k_r50 | {len(labels)} identities, {len(probes)} probes")

    # Templates must be rebuilt: they are backbone-specific.
    aligned, det, _ = pipeline.run_detection(detector, gallery, desc="gallery detect")
    gal_emb, _ = pipeline.embed_frame(embedder, aligned, det, batch=EMBED_BATCH,
                                      desc="gallery embed")
    templates = pipeline.build_templates(gallery, gal_emb, det, labels)
    print(f"    templates {templates.shape} | gallery detection {det.mean():.4f}")

    for name in pending:
        degrade = None if name == "baseline" else degradation.agent_degrader(name)
        aligned, detected, _ = pipeline.run_detection(
            detector, probes, degrade=degrade, desc=f"arcface {name}")
        emb, norm = pipeline.embed_frame(embedder, aligned, detected,
                                         batch=EMBED_BATCH, desc="embed")
        sim = emb @ templates.T
        sim[~detected] = -1.0
        summary, _ = metrics.evaluate(name, sim, probe_labels, labels, usable=detected)
        results.save_agent_results(
            f"arcface/{name}",
            probe_ids=probes.sample_id.to_numpy(), probe_labels=probe_labels,
            gallery_labels=np.array(labels), detected=detected,
            # no calibrated quality for this backbone: uniform weight, recorded as such
            quality=np.where(detected, 1.0, 0.0), norm=norm, sim=sim,
            extra={"backbone": "arcface_w600k_r50", "quality_signal": False,
                   "rank1": summary["rank-1"], "rank5": summary["rank-5"],
                   "eer": summary["EER"]})
        print(f"    {name}: rank-1 {summary['rank-1']:.4f} rank-5 {summary['rank-5']:.4f} "
              f"EER {summary['EER']:.4f} detection {detected.mean():.4f}")

    runtime.release(detector, None)


def report():
    from masface import fusion, metrics

    rows = []
    for ds in ("kinect", "lffd"):
        base = ROOT / "results" / ds / "arcface"
        if not all((base / w / "results.npz").exists() for w in ["baseline"] + BRANCHES):
            print(f"[{ds}] ArcFace not run yet, skipping")
            continue
        D = {w: dict(np.load(base / w / "results.npz", allow_pickle=True))
             for w in ["baseline"] + BRANCHES}
        labels = D["baseline"]["probe_labels"].astype(str)
        gallery = D["baseline"]["gallery_labels"].astype(str)

        def summarise(name, sim, usable):
            ok1 = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
            ok5 = metrics.correct_at_rank(sim, labels, gallery, 5, usable)
            g, i = metrics.verification_scores(sim, labels, gallery)
            return {"dataset": ds, "system": name, "rank-1": float(ok1.mean()),
                    "rank-5": float(ok5.mean()),
                    "EER": float(metrics.eer_far_frr(g, i)["eer"]),
                    "FTA": float((~usable).mean())}, ok1

        res, oks = [], {}
        for w in ["baseline"] + BRANCHES:
            r, ok = summarise("clean reference" if w == "baseline" else w,
                              D[w]["sim"], D[w]["detected"].astype(bool))
            res.append(r); oks[w] = ok

        sims = [D[b]["sim"] for b in BRANCHES]
        det = [D[b]["detected"].astype(bool) for b in BRANCHES]
        # Uniform weights: ArcFace has no quality signal, so the quality argument
        # carries no information for the rules evaluated here.
        quals = [d.astype(float) for d in det]
        best_b = max(BRANCHES, key=lambda b: oks[b].mean())
        for rule in RULES:
            sim, usable = fusion.STRATEGIES[rule](sims, quals, det)
            r, ok = summarise(rule, sim, usable)
            _, _, p = metrics.mcnemar(ok, oks[best_b])
            lo, hi = metrics.bootstrap_ci_diff(ok, oks[best_b], n_boot=N_BOOT, seed=0)
            r.update({"gain over best branch (pp)": (ok.mean() - oks[best_b].mean()) * 100,
                      "gain CI low (pp)": lo * 100, "gain CI high (pp)": hi * 100,
                      "McNemar p": p, "best branch": best_b})
            res.append(r)
        oracle = float(np.logical_or.reduce([oks[b] for b in BRANCHES]).mean())
        res.append({"dataset": ds, "system": "oracle ceiling", "rank-1": oracle})
        rows.extend(res)

    if not rows:
        print("nothing to report yet")
        return
    df = pd.DataFrame(rows)
    (ROOT / "findings").mkdir(exist_ok=True)
    out = ROOT / "findings" / "14_backbone_arcface.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kinect", "lffd"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.dataset:
        run_dataset(args.dataset, force=args.force)
    if args.report or not args.dataset:
        report()
