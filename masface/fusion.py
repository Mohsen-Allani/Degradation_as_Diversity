"""Fusion rules: how the branch similarity scores are combined into one decision.

Each branch contributes one row of similarity scores per probe, one score per
enrolled identity. A fusion rule turns the three rows into one. All rules share
the same signature::

    fuse(sims, quality, detected) -> (fused_sim, usable)

``sims``      list of (Np, Ng) similarity matrices, one per branch, probe-aligned
``quality``   list of (Np,) calibrated quality scores in [0, 1]
``detected``  list of (Np,) booleans: did this branch find a face
``usable``    (Np,) boolean: did at least one branch contribute

A branch that failed detection gets weight zero, so its placeholder score of -1
never enters the average. Probes no branch could use are scored DEAD and counted
as errors by the metrics.
"""

import warnings

import numpy as np

DEAD = -1.0


def _weights(quality, detected, transform=None):
    """Stack per-branch weights, zeroing out branches that saw nothing."""
    q = np.stack(quality).astype(float)
    d = np.stack(detected).astype(bool)
    if transform is not None:
        q = transform(q)
    w = np.where(d, q, 0.0)
    return w, d


def _combine(sims, w):
    """Weighted mean of the similarity rows, plus the usable mask."""
    S = np.stack(sims).astype(float)
    tot = w.sum(axis=0)
    usable = tot > 1e-12
    wn = w / np.where(usable, tot, 1.0)
    fused = (S * wn[:, :, None]).sum(axis=0)
    return np.where(usable[:, None], fused, DEAD), usable


# --- score-level strategies -------------------------------------------------
def equal_vote(sims, quality, detected):
    """Plain average over every branch that saw a face."""
    w, _ = _weights(quality, detected, transform=lambda q: np.ones_like(q))
    return _combine(sims, w)


def median_vote(sims, quality, detected):
    """Per-identity median instead of the mean, bounding one outlying branch."""
    S = np.stack(sims).astype(float)
    d = np.stack(detected).astype(bool)
    M = np.where(d[:, :, None], S, np.nan)
    usable = d.any(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # probes no branch saw
        fused = np.nanmedian(M, axis=0)
    fused = np.nan_to_num(fused, nan=DEAD)
    return np.where(usable[:, None], fused, DEAD), usable


def max_confidence(sims, quality, detected):
    """Highest score any branch gave, identity by identity."""
    S = np.stack(sims).astype(float)
    d = np.stack(detected).astype(bool)
    usable = d.any(axis=0)
    fused = np.where(d[:, :, None], S, -np.inf).max(axis=0)
    fused = np.where(np.isfinite(fused), fused, DEAD)
    return np.where(usable[:, None], fused, DEAD), usable


def quality_weighted(sims, quality, detected):
    """Average weighted by each branch's calibrated quality."""
    w, _ = _weights(quality, detected)
    return _combine(sims, w)


def quality_sharpened(sims, quality, detected):
    """Quality weighting with the weights squared."""
    w, _ = _weights(quality, detected, transform=lambda q: q ** 2)
    return _combine(sims, w)


def quality_softmax(sims, quality, detected, temperature=0.15):
    """Softmax over quality: near winner-take-all, still a smooth blend."""
    q = np.stack(quality).astype(float)
    d = np.stack(detected).astype(bool)
    z = np.where(d, q / temperature, -np.inf)
    with np.errstate(invalid="ignore"):                   # probes no branch saw
        z = z - z.max(axis=0, keepdims=True)
    w = np.where(np.isfinite(z), np.exp(z), 0.0)
    return _combine(sims, w)


def best_quality(sims, quality, detected):
    """Keep only the branch with the highest quality on this probe."""
    S = np.stack(sims).astype(float)
    w, _ = _weights(quality, detected)
    pick = np.argmax(w, axis=0)
    fused = S[pick, np.arange(S.shape[1]), :]
    usable = w.max(axis=0) > 1e-12
    return np.where(usable[:, None], fused, DEAD), usable


# --- scale-corrected strategies ---------------------------------------------
def _znorm(S, d):
    """Per probe, per branch: recentre and rescale that branch's own score row."""
    M = np.where(d[:, :, None], S, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # branches that saw nothing
        mu = np.nanmean(M, axis=2, keepdims=True)
        sd = np.nanstd(M, axis=2, keepdims=True)
    return np.nan_to_num((M - mu) / np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0), nan=0.0)


def znorm_equal(sims, quality, detected):
    """Z-normalise each branch's score row, then average equally."""
    S, d = np.stack(sims).astype(float), np.stack(detected).astype(bool)
    Z = _znorm(S, d)
    w = d.astype(float)
    return _combine(list(Z), w)


def znorm_quality(sims, quality, detected):
    """Same rescaling, then weight the rescaled scores by quality."""
    S, d = np.stack(sims).astype(float), np.stack(detected).astype(bool)
    Z = _znorm(S, d)
    w, _ = _weights(quality, detected)
    return _combine(list(Z), w)


# --- rank-level strategies --------------------------------------------------
def _borda_points(sims):
    """Per branch, per probe: Borda points per candidate, 1 for the top rank.

    Points are (Ng - 1 - rank) / (Ng - 1), so they run from 1 to 0 and are
    comparable across gallery sizes. Only the ordering of a branch's scores is
    used; the scale is discarded.
    """
    S = np.stack(sims).astype(float)
    A, Np, Ng = S.shape
    points = np.empty_like(S)
    base = np.arange(Ng)[None, :].repeat(Np, axis=0)
    for a in range(A):
        order = np.argsort(-S[a], axis=1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, base, axis=1)
        points[a] = (Ng - 1 - rank) / (Ng - 1)
    return points


def borda_rank(sims, quality, detected):
    """Borda count: unweighted sum of each branch's ranking of the candidates.

    The rank-level combiner of Ho, Hull and Srihari (1994): every branch that saw
    a face contributes its full ranking, and the rankings count equally. Quality
    is accepted for signature compatibility and ignored; for the quality-weighted
    variant see ``borda_quality``.

    Rank points are coarse, so two candidates can share the first place: this
    happens on 4 KinectFaceDB probes and 8 LFFD probes. No tie rule is applied;
    NumPy's sort decides, and on another processor the rank-1 accuracy can move
    by a photo or two from the published 0.9679 and 0.9720.
    """
    points = _borda_points(sims)
    d = np.stack(detected).astype(bool)
    return _combine(list(points), d.astype(float))


def borda_quality(sims, quality, detected):
    """Borda points weighted by each branch's calibrated quality.

    Not a rank-level rule in the usual sense: it reintroduces the score-derived
    quantity a Borda count discards. Excluded from the paper's tables.
    """
    points = _borda_points(sims)
    w, _ = _weights(quality, detected)
    return _combine(list(points), w)


# --- registry ---------------------------------------------------------------
STRATEGIES = {
    "equal vote":        equal_vote,
    "median vote":       median_vote,
    "max confidence":    max_confidence,
    "quality weighted":  quality_weighted,
    "quality sharpened": quality_sharpened,
    "quality softmax":   quality_softmax,
    "best quality only": best_quality,
    "z-norm equal":      znorm_equal,
    "z-norm quality":    znorm_quality,
    "borda rank":        borda_rank,
    "borda quality":     borda_quality,
}

# The rules the paper tabulates: every rule except the quality-weighted Borda.
# Scripts that build paper tables and figures iterate over this, not STRATEGIES.
PAPER_STRATEGIES = [s for s in STRATEGIES if s != "borda quality"]

# The nine rules that combine the branches. "best quality only" is excluded: it
# selects one branch and discards the others, and is reported separately. This is
# the set whose rank-1 spread the paper quotes.
COMBINATION_STRATEGIES = [s for s in PAPER_STRATEGIES if s != "best quality only"]

# Of those nine, the eight that combine scores; "borda rank" combines ranks. The
# score-level spread is quoted separately, since a rank-level rule discards score
# scale and is not comparable on the same axis.
SCORE_LEVEL_STRATEGIES = [s for s in COMBINATION_STRATEGIES if s != "borda rank"]

DESCRIPTIONS = {
    "equal vote":
        "Unweighted mean of the branch score rows; the reference any weighting "
        "scheme has to beat.",
    "median vote":
        "Per-identity median of the branch scores, bounding the influence of one "
        "outlying branch.",
    "max confidence":
        "Per identity, the highest score any branch gave.",
    "quality weighted":
        "Mean weighted by each branch's calibrated quality, so a branch with a "
        "degraded view contributes less.",
    "quality sharpened":
        "Quality weighting with the weights squared, widening the gap between a "
        "clear and a poor view.",
    "quality softmax":
        "Softmax over quality: most weight on the best-placed branch, a small "
        "share for the rest.",
    "best quality only":
        "Keep the single highest-quality branch per probe and discard the others; "
        "tests whether combining beats selecting.",
    "z-norm equal":
        "Branches have different score scales. Z-normalise each branch's score "
        "row, then average equally.",
    "z-norm quality":
        "Z-normalise, then weight by quality.",
    "borda rank":
        "Unweighted sum of the branch rankings (Ho et al., 1994). Invariant to "
        "score scale, but discards score margin.",
    "borda quality":
        "Borda points weighted by quality. Not reported: weighting rank points by "
        "a score-derived quantity undoes the point of a rank-level rule.",
}


def oracle_ceiling(ok_per_agent):
    """Share of probes at least one branch got right.

    Not a rule: it is the accuracy of a system always told which branch to trust.
    Reported so a fusion gain can be read against the headroom available. Combining
    scores can occasionally recover a probe all three branches miss, so it is a
    reference level rather than a strict bound.
    """
    return float(np.stack(ok_per_agent).any(axis=0).mean())
