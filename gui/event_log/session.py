"""Session identity and activation rule for the event log (stdlib only)."""
import hashlib
import os
import subprocess
import uuid
from typing import Optional

EVENTS_FILE = 'events.jsonl'
PROVENANCE_FILE = 'provenance.json'
LOG_FILES = (EVENTS_FILE, PROVENANCE_FILE)


def _mask_pngs(mask_dir: str) -> list:
    """Literal listing of *.png (no glob, so [ * ? in paths are safe).

    A missing directory means "no masks"; any other OSError (e.g. permission) propagates.
    """
    try:
        with os.scandir(mask_dir) as it:
            return [e.path for e in it if e.name.endswith('.png')]
    except (FileNotFoundError, NotADirectoryError):
        return []


def count_mask_pngs(mask_dir: str) -> int:
    return len(_mask_pngs(mask_dir))


def _has_masks(workspace: str) -> bool:
    return bool(_mask_pngs(os.path.join(workspace, 'masks')))


def should_activate(workspace: str) -> tuple:
    """Read-only decision; never creates anything. Unreadable masks/ -> (False, 'unreadable')."""
    if os.path.isfile(os.path.join(workspace, EVENTS_FILE)):
        return True, 'continued'
    try:
        has_masks = _has_masks(workspace)
    except OSError:
        return False, 'unreadable'
    if not has_masks:
        return True, 'new'
    return False, 'existing_data'


def new_session_id() -> str:
    return uuid.uuid4().hex


def _git(repo_dir: str, *args: str) -> bytes:
    # Runs on the GUI thread at startup: no index lock, short timeout.
    return subprocess.run(['git', '--no-optional-locks', '-C', repo_dir, *args], check=True,
                          capture_output=True, timeout=5).stdout


def git_info(repo_dir: str) -> dict:
    """HEAD, dirty flag, sha256 of ``git diff HEAD`` and of ``git status --porcelain``.

    ``status_sha256`` also covers untracked files, which ``git diff`` does not show.
    """
    try:
        commit = _git(repo_dir, 'rev-parse', 'HEAD').decode().strip()
        status = _git(repo_dir, 'status', '--porcelain')
        dirty = bool(status.strip())
        diff = status_hash = None
        if dirty:
            diff = hashlib.sha256(_git(repo_dir, 'diff', 'HEAD')).hexdigest()
            status_hash = hashlib.sha256(status).hexdigest()
        return {'commit': commit, 'dirty': dirty, 'diff_sha256': diff,
                'status_sha256': status_hash}
    except Exception as e:
        return {'commit': None, 'error': str(e)}


# Mask saves run on daemon threads and can land after the last event; copies (cp -r) also shift
# mtimes. Only a mask newer than the log by more than this counts as a possible unlogged edit.
CONTINUITY_TOLERANCE_S = 30.0


def max_mask_minus_log_s(events_path: str, mask_dir: str) -> Optional[float]:
    """Newest mask mtime minus events.jsonl mtime (s); None without a log or without masks."""
    if not os.path.isfile(events_path):
        return None
    masks = [os.path.getmtime(p) for p in _mask_pngs(mask_dir)]
    if not masks:
        return None
    return round(max(masks) - os.path.getmtime(events_path), 3)


def continuity_from(events_exists: bool, offset: Optional[float]) -> str:
    """'new' (no log), 'gap' (a mask is newer than the log beyond the tolerance) or 'continued'.

    ``offset`` is ``max_mask_minus_log_s`` for the same log and mask directory.
    """
    if not events_exists:
        return 'new'
    if offset is not None and offset > CONTINUITY_TOLERANCE_S:
        return 'gap'
    return 'continued'


def log_continuity(events_path: str, mask_dir: str) -> str:
    return continuity_from(os.path.isfile(events_path), max_mask_minus_log_s(events_path, mask_dir))
