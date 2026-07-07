"""SCRFD face detection and alignment (InsightFace, detection module only)."""

from insightface.app import FaceAnalysis
from insightface.utils import face_align

from . import config


def _pick(faces, img_shape):
    """Index of the subject face among all faces SCRFD returned.

    All three databases frame one subject centrally, so the face is selected by
    InsightFace's ``max_num=1`` metric: bounding-box area penalised by squared
    distance from the frame centre. Selecting by detection score instead picks a
    sharp background head over a degraded central subject (LFW: 0.9800 vs 0.9958
    verification accuracy); area alone scores 0.9707.
    """
    h, w = img_shape[:2]
    cy, cx = h / 2.0, w / 2.0

    def metric(f):
        x1, y1, x2, y2 = f.bbox
        area = (x2 - x1) * (y2 - y1)
        off = ((x1 + x2) / 2.0 - cx) ** 2 + ((y1 + y2) / 2.0 - cy) ** 2
        return area - off * 2.0

    return max(range(len(faces)), key=lambda i: metric(faces[i]))


class Detector:
    """Wraps InsightFace SCRFD; returns an aligned 112x112 crop or a failure flag."""

    def __init__(self, det_size=config.DET_SIZE):
        providers = config.get_providers()
        try:
            self.app = FaceAnalysis(allowed_modules=["detection"],
                                    providers=providers,
                                    provider_options=config.get_provider_options(providers))
        except TypeError:
            # older insightface passes only ``providers`` through to InferenceSession
            self.app = FaceAnalysis(allowed_modules=["detection"], providers=providers)
        self.app.prepare(ctx_id=config.get_ctx_id(), det_size=det_size)

    def close(self):
        """Release the ONNX session. See masface.runtime.release()."""
        from . import runtime
        runtime._drop_onnx(self)

    def detect_align(self, img_bgr):
        """Return (aligned_bgr_112 | None, meta). The central subject is kept; see _pick."""
        faces = self.app.get(img_bgr)
        if not faces:
            return None, {"detected": False, "n_faces": 0, "det_score": 0.0}
        face = faces[_pick(faces, img_bgr.shape)]
        aligned = face_align.norm_crop(img_bgr, face.kps, image_size=config.IMAGE_SIZE)
        return aligned, {"detected": True, "n_faces": len(faces),
                         "det_score": float(face.det_score)}
