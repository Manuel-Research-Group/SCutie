"""Mask propagation by the SAM server, behind the part of InferenceCore the GUI loop uses.

``step(image, mask, ...)`` records a reference frame, ``step(image)`` propagates to the current
frame. Unlike Cutie, SAM needs to know which frame it is looking at, so the controller passes
``context``, a callable returning (frame, n_frames, 'forward' | 'backward', num_objects).

References are what Cutie calls permanent memory: they stay until the memory is cleared, and
each propagation run starts a fresh server session from them. The server answers with a hard
label map, so the returned probabilities are 0 or 1.
"""
import io
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image

from .event_log.models import ModelDescriptor, describe_sam
from .sam_click_controller import SamServerError, _to_rgb_uint8, sam_request

MAX_REFERENCES = 8  # sent per run, nearest to its first frame; SAM attends to 4 at a time
TIMEOUT_S = 120


def pack(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


class SamPropagator:
    def __init__(self, api_url: str, info: dict, context: Callable[[], Tuple], device='cuda'):
        self.api_url = api_url.rstrip('/')
        self.info = info
        self.context = context
        self.device = device
        self.http = requests.Session()
        self.references: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._running = False  # the server session matches self.references
        self._server_holds_run = False

    def describe(self) -> ModelDescriptor:
        return describe_sam(self.info, 'propagator', self.api_url, task='mask_propagation',
                            max_references=MAX_REFERENCES)

    # --- InferenceCore surface --------------------------------------------------------
    def step(self, image: torch.Tensor, mask: Optional[torch.Tensor] = None,
             objects: Optional[List[int]] = None, *, idx_mask: bool = True,
             force_permanent: bool = False) -> torch.Tensor:
        frame, n_frames, direction, num_objects = self.context()
        rgb = _to_rgb_uint8(image)
        if mask is None:
            if not self._running:
                self._start(frame, n_frames, direction)
            png = self._post('step', pack(frame=frame, image=rgb))
            labels = np.array(Image.open(io.BytesIO(png)))
        else:
            if not idx_mask:  # one channel per object
                mask = torch.where(mask.max(0).values > 0.5, mask.argmax(0) + 1, 0)
            labels = mask.cpu().numpy().astype(np.uint8)
            self._running = False
            if labels.any():
                self.references[frame] = (rgb, labels)
            else:
                self.references.pop(frame, None)
        onehot = F.one_hot(torch.from_numpy(labels).to(self.device).long(), num_objects + 1)
        return onehot.permute(2, 0, 1).float()

    def _start(self, frame: int, n_frames: int, direction: str) -> None:
        if not self.references:
            raise SamServerError('nothing to propagate: no frame with a mask was given')
        frames = sorted(self.references, key=lambda f: abs(f - frame))[:MAX_REFERENCES]
        self._server_holds_run = True  # even if this fails half way
        self._post('start', pack(
            frames=np.array(frames), images=np.stack([self.references[f][0] for f in frames]),
            masks=np.stack([self.references[f][1] for f in frames]),
            n_frames=n_frames, reverse=direction == 'backward'))
        self._running = True

    def _post(self, what: str, body: bytes = b'', timeout: float = TIMEOUT_S) -> bytes:
        return sam_request(self.http, 'POST', f'{self.api_url}/propagation/{what}', data=body,
                           timeout=timeout,
                           headers={'Content-Type': 'application/octet-stream'}).content

    def end_run(self) -> None:
        """Free the server's memory of this run; the references stay."""
        self._running = False
        if self._server_holds_run:
            self._server_holds_run = False
            try:
                self._post('stop', timeout=10)
            except SamServerError:
                pass  # the server is gone, and its memory with it

    def clear_memory(self) -> None:
        self.end_run()
        self.references = {}

    def clear_non_permanent_memory(self) -> None:
        self.end_run()

    def clear_sensory_memory(self) -> None:
        self.end_run()

    def update_config(self, cfg) -> None:
        """Cutie's memory settings do not apply to SAM."""
