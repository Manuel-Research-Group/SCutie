import json
from typing import Optional


def _ends_without_newline(path: str) -> bool:
    """True when ``path`` exists, is non-empty and its last byte is not ``\\n`` (crash mid-write)."""
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, 2)
            if fh.tell() == 0:
                return False
            fh.seek(-1, 2)
            return fh.read(1) != b'\n'
    except FileNotFoundError:
        return False


class JsonlRecorder:
    """Appends one JSON line per envelope. The file is opened lazily and never rewritten.

    Before the first append, a log whose tail was cut mid-line (previous session crashed while
    writing) gets one ``\\n`` so the new line is not glued to the fragment; existing bytes are
    never changed.
    """

    def __init__(self, path: str):
        self.path = path
        self._fh: Optional[object] = None

    def __call__(self, envelope: dict) -> None:
        if self._fh is None:
            repair = _ends_without_newline(self.path)
            self._fh = open(self.path, 'a', encoding='utf-8')
            if repair:
                self._fh.write('\n')
        self._fh.write(json.dumps(envelope, ensure_ascii=False) + '\n')
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
