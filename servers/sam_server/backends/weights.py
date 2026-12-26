import hashlib
import os
from typing import Tuple


def file_fingerprint(path: str) -> Tuple[str, int]:
    if not path or not os.path.isfile(path):
        return '', 0
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest(), os.path.getsize(path)
