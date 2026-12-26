"""Per-stroke accumulator for brush/eraser audit events.

``add`` runs on every mouse-motion event while painting, so it only appends floats. numpy is
needed only by ``finish`` (via ``measure``), imported there to keep this module numpy-free.
"""
import math


class StrokeAccumulator:
    def __init__(self, obj: int, frame: int, tool: str, effective_erase: bool, radius: int,
                 mask_before, t0: float):
        self.obj = int(obj)
        self.frame = int(frame)
        self.tool = str(tool)
        self.effective_erase = bool(effective_erase)
        self.radius = int(radius)
        self.mask_before = mask_before  # caller passes a copy taken before painting
        self.t0 = float(t0)
        self._xs = []
        self._ys = []

    def add(self, x: float, y: float) -> None:
        self._xs.append(float(x))
        self._ys.append(float(y))

    def _path_px(self) -> float:
        xs, ys = self._xs, self._ys
        return float(sum(math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
                         for i in range(1, len(xs))))

    def finish(self, mask_after, t1: float) -> dict:
        from gui.event_log import measure
        diff = measure.edit_diff(self.mask_before, mask_after, self.obj)
        diff.pop('lost_to', None)  # brush_stroke reports removed/taken_from only
        return {'obj': self.obj, 'frame': self.frame, 'tool': self.tool,
                'effective_erase': self.effective_erase, 'radius': self.radius,
                'n_points': len(self._xs), 'path_px': self._path_px(),
                'duration_s': float(t1) - self.t0, **diff}
