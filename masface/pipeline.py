"""Detection, embedding and template stages shared by every run."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
from tqdm.auto import tqdm

from . import config, _env

_env.configure_cv2()


def _prefetch(items, fn, workers, lookahead):
    """Apply ``fn`` on worker threads, yielding results in the original order.

    At most ``lookahead`` items are ever in flight, so memory stays bounded no
    matter how large the frame is. Order is preserved, so results remain
    deterministic and aligned with ``frame``.
    """
    it = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = deque()
        for _ in range(lookahead):
            try:
                futures.append(ex.submit(fn, next(it)))
            except StopIteration:
                break
        while futures:
            done = futures.popleft()
            try:
                futures.append(ex.submit(fn, next(it)))
            except StopIteration:
                pass
            yield done.result()


def run_detection(detector, frame, degrade=None, desc="detect", workers=None,
                  prefetch=None):
    """Read each image, optionally degrade it, then detect and align.

    ``degrade`` is a callable (image, sample_id) -> image applied to the full
    image before detection, so a degradation-induced miss is a real outcome.

    Reading and degrading run on worker threads while the detector works on the
    previous image; both release the GIL (OpenCV and NumPy do), so disk latency
    and CPU degradation overlap GPU inference instead of queueing in front of
    it. Detection itself stays serial on the calling thread: the ONNX session is
    shared, and one GPU has nothing to gain from concurrent submission.

    Degradation is keyed by ``sample_id``, not by arrival order, so threading
    cannot change any pixel of the result.

    Returns (aligned_crops, detected_mask, det_scores).
    """
    workers = workers or config.IO_WORKERS
    prefetch = prefetch or config.PREFETCH

    def load(item):
        sid, path = item
        img = cv2.imread(path)
        if img is None:
            return None
        if degrade is not None:
            img = degrade(img, int(sid))
        return img

    items = list(zip(frame["sample_id"], frame["path"]))
    aligned, detected, scores = [], [], []
    for img in tqdm(_prefetch(items, load, workers, prefetch),
                    total=len(items), desc=desc):
        if img is None:
            aligned.append(None); detected.append(False); scores.append(0.0)
            continue
        crop, meta = detector.detect_align(img)
        aligned.append(crop)
        detected.append(meta["detected"])
        scores.append(meta["det_score"])
    return aligned, np.array(detected), np.array(scores)


def embed_frame(embedder, aligned, detected, batch=64, desc="embed"):
    """Embed detected crops. Returns (unit_embeddings, feature_norms)."""
    emb = np.zeros((len(aligned), config.EMBEDDING_SIZE), dtype=np.float32)
    norm = np.zeros(len(aligned), dtype=np.float32)
    idx = [i for i, d in enumerate(detected) if d and aligned[i] is not None]
    for s in tqdm(range(0, len(idx), batch), desc=desc):
        chunk = idx[s:s + batch]
        units, norms = embedder.embed_batch([aligned[i] for i in chunk])
        for j, i in enumerate(chunk):
            emb[i] = units[j]; norm[i] = norms[j]
    return emb, norm


def build_templates(gallery_frame, gal_emb, gal_detected, labels):
    """Mean L2-normalized embedding per identity, in the shared label order."""
    templates = np.zeros((len(labels), config.EMBEDDING_SIZE), dtype=np.float32)
    for k, ident in enumerate(labels):
        rows = np.where(gallery_frame["identity"].to_numpy() == ident)[0]
        vecs = [gal_emb[i] for i in rows if gal_detected[i]]
        if vecs:
            m = np.mean(vecs, axis=0)
            templates[k] = m / (np.linalg.norm(m) + 1e-9)
    return templates


def save_templates(templates, labels, path=None):
    path = Path(path or config.ARTIFACTS_DIR / "templates.npz")
    np.savez_compressed(path, templates=templates, labels=np.asarray(labels))
    return path


def load_templates(path=None):
    path = Path(path or config.ARTIFACTS_DIR / "templates.npz")
    d = np.load(path, allow_pickle=True)
    return d["templates"], d["labels"].tolist()


def load_or_build_templates(detector, embedder, split, labels, force=False):
    """Return clean-gallery templates, building and caching them on first use.

    The gallery is never degraded, so the templates are identical for every
    branch; caching keeps them byte-for-byte shared.
    """
    path = config.ARTIFACTS_DIR / "templates.npz"
    if path.exists() and not force:
        templates, saved_labels = load_templates(path)
        if list(saved_labels) == list(labels):
            print(f"templates: loaded {templates.shape} from cache")
            return templates
        print("templates: cached label order differs, rebuilding")
    gallery = split[split.role == "gallery"].reset_index(drop=True)
    aligned, detected, _ = run_detection(detector, gallery, desc="gallery detect")
    emb, _ = embed_frame(embedder, aligned, detected, desc="gallery embed")
    templates = build_templates(gallery, emb, detected, labels)
    save_templates(templates, labels, path)
    print(f"templates: built {templates.shape} | gallery detection rate {detected.mean():.3f}")
    return templates
