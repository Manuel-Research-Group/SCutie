"""Debounced brush_size_changed emission (audit only; Qt-free so it is testable in-process).

Dial/slider changes arrive one per step while dragging; they are coalesced into a single event
once ``timer`` (a single-shot timer the GUI wires to ``flush``) stays quiet. ``old`` is the size
when the burst started, ``new`` the last value seen. ``[``/``]`` key changes emit at once, after
flushing a pending dial burst so the two never overlap.
"""
from typing import Callable, Optional

from gui.event_log.events import BrushSizeChanged, Event

DEBOUNCE_MS = 400


class BrushSizeLog:
    def __init__(self, emit: Callable[[Event], None], timer):
        self._emit = emit
        self._timer = timer  # needs start() (restarts when running) and stop()
        self._old: Optional[int] = None
        self._new: Optional[int] = None

    def dial_changed(self, old: int, new: int) -> None:
        if self._old is None:
            self._old = int(old)
        self._new = int(new)
        self._timer.start()

    def flush(self) -> None:
        self._timer.stop()
        old, new = self._old, self._new
        self._old = self._new = None
        if old is not None and old != new:
            self._emit(BrushSizeChanged(old=old, new=new, origin='dial'))

    def key_changed(self, old: int, new: int) -> None:
        self.flush()
        if int(old) != int(new):
            self._emit(BrushSizeChanged(old=int(old), new=int(new), origin='key'))
