"""Identification and verification metrics.

One scoring protocol, applied identically to single branches and to every fusion
rule: every probe in the split is scored, and a probe whose face was never
detected counts as an error rather than being dropped.

Undetected probes stay in the denominator. Filtering them out would grade a
single branch on the images it could see and a fused system on the images any
branch could see, which are two different denominators.

Verification follows the same rule: an undetected probe keeps its placeholder
score of -1, so its genuine pair is rejected at every threshold and counts as a
false rejection.
"""

import numpy as np
import pandas as pd

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# --- per-probe outcomes -----------------------------------------------------
def correct_at_rank(sim, probe_labels, gallery_labels, k=1, usable=None):
    """Boolean per probe: is the true identity within the top k? Failures are False."""
    order = np.argsort(-np.asarray(sim), axis=1)[:, :k]
    ranked = np.asarray(gallery_labels)[order]
    hit = (ranked == np.asarray(probe_labels)[:, None]).any(axis=1)
    if usable is not None:
        hit = hit & np.asarray(usable, dtype=bool)
    return hit


def macro_accuracy(ok, probe_labels):
    """Mean of per-identity accuracy, so every person counts once."""
    labels = np.asarray(probe_labels)
    return float(np.mean([ok[labels == u].mean() for u in np.unique(labels)]))


def cmc_curve(sim, probe_labels, gallery_labels, max_rank=20, valid=None):
    order = np.argsort(-np.asarray(sim), axis=1)
    ranked = np.asarray(gallery_labels)[order]
    hits = ranked == np.asarray(probe_labels)[:, None]
    first = np.argmax(hits, axis=1)
    found = hits.any(axis=1)
    if valid is not None:
        found = found & np.asarray(valid, dtype=bool)
    max_rank = min(max_rank, np.shape(sim)[1])
    return np.array([(found & (first < r)).mean() for r in range(1, max_rank + 1)])


# --- verification -----------------------------------------------------------
def verification_scores(sim, probe_labels, gallery_labels):
    match = np.asarray(probe_labels)[:, None] == np.asarray(gallery_labels)[None, :]
    sim = np.asarray(sim)
    return sim[match], sim[~match]


def eer_far_frr(genuine, impostor, n=2000):
    lo = min(genuine.min(), impostor.min())
    hi = max(genuine.max(), impostor.max())
    thr = np.linspace(lo, hi, n)
    far = np.array([(impostor >= t).mean() for t in thr])
    frr = np.array([(genuine < t).mean() for t in thr])
    i = int(np.argmin(np.abs(far - frr)))
    return {"eer": float((far[i] + frr[i]) / 2), "threshold": float(thr[i]),
            "thr": thr, "far": far, "frr": frr}


def roc(genuine, impostor, n=500):
    lo = min(genuine.min(), impostor.min())
    hi = max(genuine.max(), impostor.max())
    thr = np.linspace(hi, lo, n)
    tpr = np.array([(genuine >= t).mean() for t in thr])
    fpr = np.array([(impostor >= t).mean() for t in thr])
    return {"fpr": fpr, "tpr": tpr, "auc": float(_trapz(tpr, fpr))}


# --- one call per system ----------------------------------------------------
def evaluate(name, sim, probe_labels, gallery_labels, usable, max_rank=20):
    """Score one system on ALL probes. Returns (summary_dict, curves_dict).

    ``usable`` marks probes the system could act on. Probes where it is False are
    kept in the denominator and counted as errors.
    """
    usable = np.asarray(usable, dtype=bool)
    ok1 = correct_at_rank(sim, probe_labels, gallery_labels, 1, usable)
    ok5 = correct_at_rank(sim, probe_labels, gallery_labels, 5, usable)
    cmc = cmc_curve(sim, probe_labels, gallery_labels, max_rank, usable)
    gen, imp = verification_scores(sim, probe_labels, gallery_labels)
    eer_v, roc_v = eer_far_frr(gen, imp), roc(gen, imp)
    summary = {
        "system": name,
        "rank-1": float(ok1.mean()),
        "rank-5": float(ok5.mean()),
        "rank-1 per person": macro_accuracy(ok1, probe_labels),
        "EER": eer_v["eer"],
        "AUC": roc_v["auc"],
        "usable probes": float(usable.mean()),
        "errors": int((~ok1).sum()),
    }
    return summary, {"cmc": cmc, "roc": roc_v, "eer": eer_v, "ok1": ok1}


# --- is a difference real? --------------------------------------------------
def mcnemar(ok_a, ok_b):
    """Exact paired test on the same probes. Returns (a_only, b_only, p)."""
    from math import comb
    ok_a, ok_b = np.asarray(ok_a, bool), np.asarray(ok_b, bool)
    n01 = int((~ok_a & ok_b).sum())      # b right, a wrong
    n10 = int((ok_a & ~ok_b).sum())      # a right, b wrong
    n = n01 + n10
    if n == 0:
        return n10, n01, 1.0
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    return n10, n01, float(p)


def bootstrap_ci_diff(ok_a, ok_b, n_boot=2000, alpha=0.05, seed=0):
    """CI for (a - b) using the SAME resampled probes for both — they are paired."""
    a, b = np.asarray(ok_a, dtype=float), np.asarray(ok_b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    draws = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return (float(np.percentile(draws, 100 * alpha / 2)),
            float(np.percentile(draws, 100 * (1 - alpha / 2))))


# --- the full verification sheet -------------------------------------------
def verification_report(name, sim, probe_labels, gallery_labels, usable, n_thr=2000):
    """Full identification and verification sheet for one system.

    Returns identification accuracy (rank-1/5/10), verification error rates (FAR,
    FRR, EER), operating points (TAR at FAR = 10%, 1%, 0.1%, 0.01%), score
    separability (AUC and d-prime) and the failure-to-acquire rate.

    FTA is reported separately so that a detection failure can be distinguished
    from a misidentification. Undetected probes still count as rank-1 errors and
    still enter FRR.
    """
    sim = np.asarray(sim, dtype=float)
    usable = np.asarray(usable, dtype=bool)
    labels = np.asarray(gallery_labels)

    ok = {k: correct_at_rank(sim, probe_labels, labels, k, usable) for k in (1, 5, 10)}
    gen, imp = verification_scores(sim, probe_labels, labels)

    lo, hi = min(gen.min(), imp.min()), max(gen.max(), imp.max())
    thr = np.linspace(lo, hi, n_thr)
    far = np.array([(imp >= t).mean() for t in thr])
    frr = np.array([(gen < t).mean() for t in thr])
    i = int(np.argmin(np.abs(far - frr)))

    roc_v = roc(gen, imp)
    pooled_sd = np.sqrt((gen.var() + imp.var()) / 2)
    dprime = float(abs(gen.mean() - imp.mean()) / pooled_sd) if pooled_sd > 1e-12 else float("inf")

    ops = []
    for target in (0.10, 0.01, 0.001, 0.0001):
        j = int(np.argmin(np.abs(far - target)))
        ops.append({"operating point": f"FAR = {target:.2%}".rstrip("0").rstrip("."),
                    "threshold": float(thr[j]), "FAR": float(far[j]), "FRR": float(frr[j]),
                    "TAR (accepted correctly)": float(1 - frr[j])})
    ops.append({"operating point": "equal error rate", "threshold": float(thr[i]),
                "FAR": float(far[i]), "FRR": float(frr[i]),
                "TAR (accepted correctly)": float(1 - frr[i])})

    return {
        "system": name,
        "rank-1": float(ok[1].mean()), "rank-5": float(ok[5].mean()),
        "rank-10": float(ok[10].mean()),
        "rank-1 per person": macro_accuracy(ok[1], probe_labels),
        "EER": float((far[i] + frr[i]) / 2), "EER threshold": float(thr[i]),
        "AUC": roc_v["auc"], "d-prime": dprime,
        "FTA": float((~usable).mean()),
        "probes": int(len(sim)), "errors": int((~ok[1]).sum()),
        "genuine pairs": int(gen.size), "impostor pairs": int(imp.size),
        "genuine": gen, "impostor": imp, "thr": thr, "far": far, "frr": frr,
        "operating points": pd.DataFrame(ops),
        "ok1": ok[1],
    }
