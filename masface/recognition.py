"""MagFace embedder.

Returns, per aligned face, an L2-normalized embedding (for cosine matching) and
the raw feature norm (the MagFace quality signal). Preprocessing follows the
official inference: BGR image scaled to [0, 1], single non-flipped forward pass,
un-normalized output.
"""

from collections import OrderedDict
import numpy as np
import torch

from .backbone import iresnet100
from . import config

_PREFIXES = ("features.module.", "module.features.", "module.", "features.")


class MagFaceEmbedder:
    def __init__(self, weights=config.MAGFACE_WEIGHTS, device=None):
        self.device = device or config.get_torch_device()
        self.model = iresnet100(num_classes=config.EMBEDDING_SIZE)
        self._load(weights)
        self.model.to(self.device).eval()
        if self.device == "cuda":
            # input shape is fixed at 112x112, so autotuning pays for itself once
            torch.backends.cudnn.benchmark = True

    def _load(self, weights):
        try:
            ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        except TypeError:                                   # older torch
            ckpt = torch.load(weights, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        target = self.model.state_dict()
        clean = OrderedDict()
        for k, v in state.items():
            nk = k
            for pre in _PREFIXES:
                if nk.startswith(pre):
                    nk = nk[len(pre):]
                    break
            if nk in target and v.shape == target[nk].shape:
                clean[nk] = v
        result = self.model.load_state_dict(clean, strict=False)
        # num_batches_tracked is a BatchNorm counter, not a weight: absent from
        # inference checkpoints and irrelevant in eval mode.
        hard_missing = [k for k in result.missing_keys if "num_batches_tracked" not in k]
        if hard_missing:
            raise RuntimeError(f"MagFace weights: unmapped params {hard_missing[:5]}")

    @staticmethod
    def _preprocess(aligned_bgr):
        return torch.from_numpy(aligned_bgr).float().div_(255.0).permute(2, 0, 1)

    @torch.no_grad()
    def embed_batch(self, aligned_list):
        """Return (unit_embeddings[N, D], feature_norms[N])."""
        x = torch.stack([self._preprocess(a) for a in aligned_list]).to(self.device)
        feats = self.model(x).cpu().numpy()
        norms = np.linalg.norm(feats, axis=1)
        return feats / (norms[:, None] + 1e-9), norms
