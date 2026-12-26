"""Session identity and activation rule for the event log (stdlib only)."""
import hashlib
import os
import subprocess
import uuid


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
    if os.path.isfile(os.path.join(workspace, 'events.jsonl')):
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
    try:
        commit = _git(repo_dir, 'rev-parse', 'HEAD').decode().strip()
        dirty = bool(_git(repo_dir, 'status', '--porcelain').strip())
        diff = None
        if dirty:
            diff = hashlib.sha256(_git(repo_dir, 'diff', 'HEAD')).hexdigest()
        return {'commit': commit, 'dirty': dirty, 'diff_sha256': diff}
    except Exception as e:
        return {'commit': None, 'error': str(e)}


def log_continuity(events_path: str, mask_dir: str) -> str:
    if not os.path.isfile(events_path):
        return 'new'
    log_mtime = os.path.getmtime(events_path)
    for p in _mask_pngs(mask_dir):
        if os.path.getmtime(p) > log_mtime:
            return 'gap'
    return 'continued'
