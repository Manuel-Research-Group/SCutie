import sys
import time
from datetime import datetime
from typing import Callable, List, Optional

from gui.event_log.events import Event

ENVELOPE_VERSION = 1


class EventBus:
    """Synchronous pub/sub bus for audit events. Inactive until start()."""

    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], datetime] = lambda: datetime.now().astimezone()):
        self._clock = clock
        self._wall = wall
        self._listeners: List[Callable[[dict], None]] = []
        self._models: dict = {}
        self._session: Optional[str] = None
        self._t0 = 0.0
        self._seq = 0
        self._error_reported = False
        self.active = False
        self.on_error: Callable[[str], None] = lambda msg: None

    def start(self, session_id: str) -> None:
        self._session = session_id
        self._models = {}
        self._t0 = self._clock()
        self._seq = 0
        self._error_reported = False
        self.active = True

    @property
    def session_id(self) -> Optional[str]:
        return self._session

    def stop(self) -> None:
        self.active = False

    def set_model(self, role: str, model_id: str) -> None:
        self._models[role] = model_id

    def subscribe(self, fn: Callable[[dict], None]) -> None:
        self._listeners.append(fn)

    def emit(self, event: Event) -> None:
        """Dispatch to every listener. Never raises: envelope and listener errors are reported."""
        if not self.active:
            return
        try:
            self._seq += 1
            envelope = {
                'v': ENVELOPE_VERSION,
                'seq': self._seq,
                'ts': self._wall().isoformat(timespec='milliseconds'),
                't_mono': round(self._clock() - self._t0, 3),
                'session': self._session,
                'event': event.NAME,
                'source': event.source,
                'models': dict(self._models),
                'data': event.data(),
            }
        except Exception as e:  # a bad event must never break the GUI
            self.report_error(f'event log envelope failed: {e!r}')
            return
        for fn in list(self._listeners):
            try:
                fn(envelope)
            except Exception as e:  # listeners must never break the GUI
                self.report_error(f'event log listener failed: {e!r}')

    def report_error(self, msg: str) -> None:
        """stderr + on_error, only for the first error of the session."""
        if self._error_reported:
            return
        self._error_reported = True
        print(msg, file=sys.stderr)
        try:
            self.on_error(msg)
        except Exception:
            pass
