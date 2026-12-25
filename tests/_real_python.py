"""Run code in a real interpreter (conftest mocks numpy & co. in-process)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_real(code: str):
    """Run `code` with sys.executable at the repo root; parse stdout as JSON."""
    proc = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'subprocess exited {proc.returncode}\n'
                           f'stderr:\n{proc.stderr}')
    return json.loads(proc.stdout)
