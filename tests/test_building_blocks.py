"""Small checks of the rules the paper states, on hand-made inputs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from masface import degradation, fusion, metrics  # noqa: E402


def test_a_missed_face_has_no_vote():
    """The blind branch prefers person 1, but only the other two may decide."""
    sims = [np.array([[0.6, 0.2]]), np.array([[0.5, 0.3]]), np.array([[-1.0, 0.9]])]
    quality = [np.array([0.5])] * 3
    found = [np.array([True]), np.array([True]), np.array([False])]
    for rule in fusion.PAPER_STRATEGIES:
        fused, usable = fusion.STRATEGIES[rule](sims, quality, found)
        assert usable[0] and np.argmax(fused[0]) == 0, rule
    fused, _ = fusion.equal_vote(sims, quality, found)
    assert fused[0] == pytest.approx([0.55, 0.25])


def test_a_probe_no_branch_saw_is_an_error():
    sims, quality = [np.full((1, 2), -1.0)] * 3, [np.array([0.0])] * 3
    for rule in fusion.PAPER_STRATEGIES:
        fused, usable = fusion.STRATEGIES[rule](sims, quality, [np.array([False])] * 3)
        assert not usable[0], rule
        assert not metrics.correct_at_rank(fused, ["a"], ["a", "b"], 1, usable)[0], rule


def test_znorm_ignores_the_scale_of_a_branch():
    rng = np.random.default_rng(0)
    a, b = rng.random((5, 8)), rng.random((5, 8))
    quality, found = [np.ones(5)] * 2, [np.ones(5, bool)] * 2
    before, _ = fusion.znorm_equal([a, b], quality, found)
    after, _ = fusion.znorm_equal([a, 10 * b + 3], quality, found)
    assert after == pytest.approx(before)


def test_eer():
    apart = metrics.eer_far_frr(np.array([0.8, 0.9]), np.array([0.1, 0.2]))
    assert apart["eer"] == 0
    # one genuine pair of four below the threshold, one impostor of four above it
    mixed = metrics.eer_far_frr(np.array([0.2, 0.7, 0.8, 0.9]), np.array([0.1, 0.15, 0.18, 0.75]))
    assert mixed["eer"] == pytest.approx(0.25, abs=0.01)


def test_mcnemar():
    a, b = np.array([1] * 17 + [0] * 7, bool), np.array([0] * 24, bool)
    assert metrics.mcnemar(a, b) == (17, 0, pytest.approx(2 / 2 ** 17))


@pytest.mark.parametrize("family", ["blur", "illumination", "occlusion"])
def test_degradation_is_repeatable(family):
    photo = np.random.default_rng(1).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    view = degradation.make_degrader(family, 0.8, 1)(photo.copy(), 7)
    assert np.array_equal(view, degradation.make_degrader(family, 0.8, 1)(photo.copy(), 7))
    assert not np.array_equal(view, photo)
    untouched = degradation.make_degrader(family, 0.0, 1)(photo.copy(), 7)
    assert np.array_equal(untouched, photo)


def test_an_unreadable_photo_stops_the_run():
    """It must not be counted as a face the detector missed."""
    pytest.importorskip("tqdm")
    from masface import pipeline
    frame = pd.DataFrame({"sample_id": [0], "path": [str(ROOT / "LICENSE")]})
    with pytest.raises(OSError, match="cannot read the image"):
        pipeline.run_detection(None, frame)
