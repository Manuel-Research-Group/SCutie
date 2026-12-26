"""Backend contract shared by every SAM-family click model.

A backend embeds an image once (set_image) and then answers prompt queries on that
embedding (predict). Prompts follow the SAM convention: points in original-image
pixels (x, y), labels 1 = positive / 0 = negative, box as xyxy pixels and an optional
low-resolution logit map from a previous step of the same model.
"""
import contextlib
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class Prediction:
    mask_logits: np.ndarray  # (C, H, W) float32, original resolution, un-thresholded
    scores: np.ndarray  # (C,) predicted IoU per candidate
    low_res_logits: np.ndarray  # (C, S, S) float32 mask_input, S = Backend.low_res_size


@dataclass
class BackendInfo:
    name: str  # e.g. 'sam3', 'sam2.1_hiera_large'
    impl: str  # package that runs it, e.g. 'sam3', 'sam2'
    weights_path: str = ''
    weights_sha256: str = ''
    weights_bytes: int = 0
    config: dict = field(default_factory=dict)
    device: str = 'cpu'


class Backend:
    info: BackendInfo
    can_propagate = False
    low_res_size = 256  # side of low_res_logits and of mask_input

    def tracker(self) -> Any:
        """Mask propagator with start / step / stop (see sam3_tracker.Sam3Tracker)."""
        raise NotImplementedError

    def set_image(self, rgb: np.ndarray) -> Any:
        """Embed an HxWx3 uint8 RGB image; return an opaque per-image state."""
        raise NotImplementedError

    def predict(self, state: Any, points: Optional[np.ndarray], labels: Optional[np.ndarray],
                box: Optional[np.ndarray], mask_input: Optional[np.ndarray],
                multimask: bool) -> Prediction:
        raise NotImplementedError


class TorchBackend(Backend):
    """Subclasses set ``_torch`` and ``device`` (torch stays out of the numpy-only fake)."""

    @contextlib.contextmanager
    def inference(self):
        cuda = self.device.startswith('cuda')
        with self._torch.inference_mode(), \
                self._torch.autocast('cuda', dtype=self._torch.bfloat16, enabled=cuda):
            yield
