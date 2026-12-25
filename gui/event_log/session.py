"""Session identity and activation rule for the event log (stdlib only)."""
import glob
import hashlib
import os
import subprocess
import uuid


def _has_masks(workspace: str) -> bool:
    return bool(glob.glob(os.path.join(workspace, 'masks', '*.png')))


def should_activate(workspace: str) -> tuple:
    """Read-only decision; never creates anything."""
    if os.path.isfile(os.path.join(workspace, 'events.jsonl')):
        return True, 'continued'
    if not _has_masks(workspace):
        return True, 'new'
    return False, 'existing_data'


def new_session_id() -> str:
    return uuid.uuid4().hex


def _git(repo_dir: str, *args: str) -> bytes:
    return subprocess.run(['git', '-C', repo_dir, *args], check=True,
                          capture_output=True, timeout=30).stdout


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
    for p in glob.glob(os.path.join(mask_dir, '*.png')):
        if os.path.getmtime(p) > log_mtime:
            return 'gap'
    return 'continued'
