"""The headline numbers of the paper, recomputed from the saved score matrices.

    pip install pytest && python -m pytest tests        # CPU only, a few seconds
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from masface import fusion, metrics  # noqa: E402

BRANCHES = ["agent_blur", "agent_lighting", "agent_occlusion"]


@pytest.mark.parametrize("ds, best, equal_vote, borda, oracle, p_value", [
    ("kinect", 0.9487, 0.9850, 0.9679, 0.9850, 1.526e-05),
    ("lffd", 0.9580, 0.9930, 0.9720, 0.9960, 9.963e-18),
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
    assert correct("borda rank").mean() == pytest.approx(borda, abs=5e-5)
    assert fusion.oracle_ceiling(single) == pytest.approx(oracle, abs=5e-5)
    assert metrics.mcnemar(correct("equal vote"), top)[2] == pytest.approx(p_value, rel=1e-3)
