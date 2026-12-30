"""The headline numbers of the paper, recomputed from the saved score matrices.

    pip install pytest && python -m pytest tests        # CPU only, a few seconds
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from masface import fusion, metrics, results  # noqa: E402

BRANCHES = ["agent_blur", "agent_lighting", "agent_occlusion"]


@pytest.mark.parametrize("ds, best, equal_vote, borda, oracle, p_value", [
    ("kinect", 0.9487, 0.9850, (452, 455), 0.9850, 1.526e-05),
    ("lffd", 0.9580, 0.9930, (1941, 1948), 0.9960, 9.963e-18),
])
def test_headline_numbers(ds, best, equal_vote, borda, oracle, p_value):
    runs = [np.load(ROOT / "results" / ds / b / "results.npz", allow_pickle=True) for b in BRANCHES]
    ids, gallery = runs[0]["probe_labels"], runs[0]["gallery_labels"]
    assert all(np.array_equal(r["probe_ids"], runs[0]["probe_ids"]) for r in runs)
    sims, quals, dets = ([r[k] for r in runs] for k in ("sim", "quality", "detected"))

    def correct(rule):
        sim, usable = fusion.STRATEGIES[rule](sims, quals, dets)
        return metrics.correct_at_rank(sim, ids, gallery, 1, usable)

    single = [metrics.correct_at_rank(s, ids, gallery, 1, d) for s, d in zip(sims, dets)]
    top = max(single, key=np.mean)
    assert top.mean() == pytest.approx(best, abs=5e-5)
    assert correct("equal vote").mean() == pytest.approx(equal_vote, abs=5e-5)
    # A few probes tie for first place under the Borda count, and the order NumPy
    # gives them depends on the processor. The paper has 453 and 1,944 correct.
    assert borda[0] <= correct("borda rank").sum() <= borda[1]
    assert fusion.oracle_ceiling(single) == pytest.approx(oracle, abs=5e-5)
    assert metrics.mcnemar(correct("equal vote"), top)[2] == pytest.approx(p_value, rel=1e-3)


@pytest.mark.parametrize("ds, rank1", [
    # Table 5, in the order of fusion.SCORE_LEVEL_STRATEGIES, then the selection baseline
    ("kinect", [0.9850, 0.9850, 0.9850, 0.9850, 0.9829, 0.9850, 0.9850, 0.9850, 0.9744]),
    ("lffd", [0.9930, 0.9905, 0.9910, 0.9920, 0.9895, 0.9890, 0.9920, 0.9915, 0.9730]),
])
def test_every_fusion_rule(ds, rank1):
    runs = [np.load(ROOT / "results" / ds / b / "results.npz", allow_pickle=True) for b in BRANCHES]
    sims, quals, dets = ([r[k] for r in runs] for k in ("sim", "quality", "detected"))
    for rule, expected in zip(fusion.SCORE_LEVEL_STRATEGIES + ["best quality only"], rank1):
        sim, usable = fusion.STRATEGIES[rule](sims, quals, dets)
        ok = metrics.correct_at_rank(sim, runs[0]["probe_labels"], runs[0]["gallery_labels"], 1, usable)
        assert ok.mean() == pytest.approx(expected, abs=6e-5), rule


@pytest.mark.parametrize("ds, people, variations", [("kinect", 52, 9), ("lffd", 100, 20)])
def test_every_variation_has_one_probe_per_person(ds, people, variations):
    probe_ids = np.load(ROOT / "results" / ds / "agent_blur" / "results.npz", allow_pickle=True)["probe_ids"]
    names, counts = np.unique(results.probe_variations(ds, probe_ids), return_counts=True)
    assert len(names) == variations
    assert (counts == people).all()
