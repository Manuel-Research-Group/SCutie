"""Deterministic numpy-only backend for tests and for running the GUI without a GPU model.

Each positive click adds a disk, each negative click removes one, the box clips the
result; mask_input is accepted and counted so tests can check the refinement chain.
"""
import numpy as np

from .base import Backend, BackendInfo, Prediction


class FakeTracker:
    """Repeats the nearest reference mask, shifted one pixel right per frame of distance."""

    def __init__(self):
        self.references = {}

    def start(self, references, num_frames, reverse=False):
        if not any(m.any() for _, m in references.values()):
            raise ValueError('the reference masks contain no object')
        self.references, self.reverse, self.num_frames = references, reverse, num_frames

    def step(self, frame, rgb):
        if not self.references:
            raise RuntimeError('no active propagation')
        ref = min(self.references, key=lambda f: abs(f - frame))
        return np.roll(self.references[ref][1], abs(frame - ref), axis=1)

    def stop(self):
        self.references = {}


class FakeBackend(Backend):
    can_propagate = True
    RADIUS = 10.0

    def __init__(self):
        self.info = BackendInfo(name='fake', impl='fake', config={'radius': self.RADIUS})
        self.calls = []

    def tracker(self):
        return FakeTracker()

    def set_image(self, rgb):
        return {'h': rgb.shape[0], 'w': rgb.shape[1]}

    def predict(self, state, points, labels, box, mask_input, multimask):
        self.calls.append({'n_points': 0 if points is None else len(points),
                           'box': box is not None, 'mask_input': mask_input is not None,
                           'multimask': multimask})
        h, w = state['h'], state['w']
        yy, xx = np.mgrid[0:h, 0:w]
        fg = np.zeros((h, w), dtype=bool)
        if box is not None:
            x1, y1, x2, y2 = box
            inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
            if points is None:
                fg |= inside
        for (x, y), lbl in zip([] if points is None else points,
                               [] if labels is None else labels):
            disk = (xx - x) ** 2 + (yy - y) ** 2 <= self.RADIUS ** 2
            fg = fg | disk if lbl == 1 else fg & ~disk
        if box is not None:
            fg &= inside
        logits = np.where(fg, 8.0, -8.0).astype(np.float32)
        n = 3 if multimask else 1
        scores = np.linspace(0.5, 0.9, n).astype(np.float32)
        return Prediction(np.repeat(logits[None], n, 0), scores,
                          np.zeros((n, self.low_res_size, self.low_res_size), dtype=np.float32))
