import json
from typing import Optional


class JsonlRecorder:
    """Appends one JSON line per envelope. The file is opened lazily and never rewritten."""

    def __init__(self, path: str):
        self.path = path
        self._fh: Optional[object] = None

    def __call__(self, envelope: dict) -> None:
        if self._fh is None:
            self._fh = open(self.path, 'a', encoding='utf-8')
        self._fh.write(json.dumps(envelope, ensure_ascii=False) + '\n')
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
