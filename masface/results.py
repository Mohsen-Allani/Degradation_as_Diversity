"""Per-branch result persistence in a shared schema.

Every run (clean reference and each branch) saves the same arrays, indexed by the
shared probe ``sample_id`` and sharing one gallery label order, so fusion can
align branches without ambiguity. Probes that failed detection are kept
(detected=False, quality=0, similarity row = -1) rather than dropped.
"""

import json
import numpy as np
import pandas as pd

from . import config


def save_agent_results(name, *, probe_ids, probe_labels, gallery_labels,
                       detected, quality, sim, norm=None, extra=None):
    """Persist one run. ``norm`` is the raw MagFace magnitude per probe.

    Storing the magnitude alongside the calibrated ``quality`` lets a
    recalibration be applied to a finished run without re-running the GPU.
    Optional, so that runs saved without it still load.
    """
    d = config.RESULTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        probe_ids=np.asarray(probe_ids),
        probe_labels=np.asarray(probe_labels),
        gallery_labels=np.asarray(gallery_labels),
        detected=np.asarray(detected),
        quality=np.asarray(quality, dtype=float),
        sim=np.asarray(sim, dtype=float),
    )
    if norm is not None:
        arrays["norm"] = np.asarray(norm, dtype=float)
    np.savez_compressed(d / "results.npz", **arrays)
    meta = {"name": name,
            "n_probes": int(len(probe_ids)),
            "n_gallery": int(len(gallery_labels)),
            "detection_rate": float(np.mean(detected))}
    if extra:
        meta.update(extra)
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


def load_agent_results(name):
    d = config.RESULTS_DIR / name
    data = dict(np.load(d / "results.npz", allow_pickle=True))
    meta = json.loads((d / "meta.json").read_text())
    return data, meta


def probe_variations(dataset, probe_ids):
    """The capture variation (Neutral, OcclusionEyes, ...) of each test probe.

    Read from results/<dataset>/probe_variations.csv, saved beside the scores so
    that the analyses per variation do not need the databases.
    """
    table = pd.read_csv(config.ROOT / "results" / dataset / "probe_variations.csv")
    return table.set_index("sample_id").loc[probe_ids, "variation"].astype(str).to_numpy()
