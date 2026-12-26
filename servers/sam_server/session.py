"""Model-agnostic click refinement on top of a Backend.

The client always sends the full prompt (box + every click so far). The server replays
it the way SAM's interactive evaluation does:

  * click 1: multimask when there is no box (a lone click is ambiguous), keep the
    candidate with the best predicted IoU;
  * click k > 1: all clicks so far + the previous step's low-res logits as mask_input,
    single mask;
  * an existing mask of the object (``prior``) is the mask_input of click 1, single mask.

The latest prefixes are cached per image, so a new click costs one decoder pass and undo
(a shorter prefix) costs none. Being a pure function of (image, box, clicks, prior), the
result never depends on hidden server state.
"""
import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .backends.base import Backend, Prediction

Click = Tuple[float, float, int]  # x, y (original pixels), label 1 = positive / 0 = negative
Box = Optional[Tuple[float, float, float, float]]

MAX_PREFIXES_PER_IMAGE = 16  # a full-resolution float mask each (8 MB at 1080p)
PRIOR_LOGIT = 5.0  # +/- value of an existing mask as mask_input


def image_id_of(rgb: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(rgb.shape).encode())
    h.update(np.ascontiguousarray(rgb).tobytes())
    return h.hexdigest()[:32]


def _best(pred: Prediction) -> Prediction:
    i = int(np.argmax(pred.scores))
    return Prediction(pred.mask_logits[i:i + 1], pred.scores[i:i + 1],
                      pred.low_res_logits[i:i + 1])


@dataclass
class ImageEntry:
    state: Any
    height: int
    width: int
    prefixes: 'OrderedDict[tuple, Prediction]' = field(default_factory=OrderedDict)

    def remember(self, key: tuple, pred: Prediction) -> None:
        self.prefixes[key] = pred
        self.prefixes.move_to_end(key)
        while len(self.prefixes) > MAX_PREFIXES_PER_IMAGE:
            self.prefixes.popitem(last=False)


def prior_logits(prior: np.ndarray, size: int) -> np.ndarray:
    """Existing mask (HxW bool) as a (1, size, size) mask_input."""
    small = Image.fromarray(prior.astype(np.float32)).resize((size, size), Image.BOX)
    return (np.asarray(small)[None] * 2 - 1) * PRIOR_LOGIT


def run_prompts(backend: Backend, entry: ImageEntry, clicks: Sequence[Click],
                box: Box, prior: Optional[np.ndarray] = None) -> Prediction:
    if not clicks and box is None:
        raise ValueError('need at least one click or a box')
    # what every prefix starts from
    start = (None if box is None else tuple(float(v) for v in box),
             None if prior is None else hashlib.sha256(np.packbits(prior)).digest())
    box_np = None if box is None else np.asarray(box, dtype=np.float32)

    if not clicks:
        key = (start, ())
        if key not in entry.prefixes:
            entry.remember(key, _best(backend.predict(entry.state, None, None, box_np, None,
                                                      multimask=False)))
        return entry.prefixes[key]

    clicks = tuple((float(x), float(y), int(lbl)) for x, y, lbl in clicks)
    done = next((k for k in range(len(clicks), 0, -1) if (start, clicks[:k]) in entry.prefixes),
                0)
    prev: Optional[Prediction] = None
    if done:
        prev = entry.prefixes[(start, clicks[:done])]
        entry.prefixes.move_to_end((start, clicks[:done]))
    for k in range(done + 1, len(clicks) + 1):
        prefix = clicks[:k]
        pts = np.array([[c[0], c[1]] for c in prefix], dtype=np.float32)
        lbls = np.array([c[2] for c in prefix], dtype=np.int32)
        if k == 1:
            mask_input = None if prior is None else prior_logits(prior, backend.low_res_size)
            pred = backend.predict(entry.state, pts, lbls, box_np, mask_input,
                                   multimask=box_np is None and prior is None)
        else:
            pred = backend.predict(entry.state, pts, lbls, box_np, prev.low_res_logits,
                                   multimask=False)
        prev = _best(pred)
        entry.remember((start, prefix), prev)
    return prev


class ImageStore:
    """LRU of embedded images; embeddings live on the GPU, so keep it small."""

    def __init__(self, capacity: int = 4):
        self.capacity = capacity
        self._entries: 'OrderedDict[str, ImageEntry]' = OrderedDict()

    def get(self, image_id: str) -> Optional[ImageEntry]:
        entry = self._entries.get(image_id)
        if entry is not None:
            self._entries.move_to_end(image_id)
        return entry

    def put(self, image_id: str, entry: ImageEntry) -> None:
        self._entries[image_id] = entry
        self._entries.move_to_end(image_id)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def ids(self) -> List[str]:
        return list(self._entries)
