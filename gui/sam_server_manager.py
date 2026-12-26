"""Starts / stops the SAM click server (servers/sam_server) as a child process of the GUI.

Qt-free on purpose: the controller polls readiness with a QTimer, this module only owns
the process. The server runs in its own conda env through `conda run`, so the GUI env
never imports sam2/sam3.
"""
import os
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from os import path
from typing import List, Optional

REPO_ROOT = path.dirname(path.dirname(path.abspath(__file__)))

# GUI choice -> server --model, and the name the server reports in /info
MODELS = {
    'SAM3': {'model': 'sam3', 'label': 'SAM 3'},
    'SAM2.1': {'model': 'sam2.1', 'label': 'SAM 2.1'},
}


@dataclass
class SamServerSettings:
    env: str = 'sam3'
    port: int = 7263
    autostart: bool = True
    sam3_checkpoint: str = ''  # empty = HF facebook/sam3 (cached after the first download)
    sam2_checkpoint: str = 'gui/sam2/checkpoints/sam2.1_hiera_large.pt'

    @classmethod
    def from_cfg(cls, cfg) -> 'SamServerSettings':
        section = cfg.get('sam_server', None) or {}
        defaults = cls()
        return cls(**{k: type(getattr(defaults, k))(section[k]) if section.get(k) is not None
                      else getattr(defaults, k) for k in defaults.__dict__})

    @property
    def url(self) -> str:
        return f'http://127.0.0.1:{self.port}'

    def checkpoint_for(self, choice: str) -> str:
        ckpt = self.sam3_checkpoint if choice == 'SAM3' else self.sam2_checkpoint
        if ckpt and not path.isabs(ckpt):
            ckpt = path.join(REPO_ROOT, ckpt)
        return ckpt


def expected_name(choice: str, settings: SamServerSettings) -> str:
    """Backend name /info reports for this choice (see servers/sam_server/backends)."""
    if choice == 'SAM3':
        return 'sam3'
    return path.splitext(path.basename(settings.checkpoint_for(choice)))[0]


class SamServerManager:
    def __init__(self, settings: SamServerSettings):
        self.settings = settings
        self.proc: Optional[subprocess.Popen] = None
        self.launched: Optional[List[str]] = None  # command line of proc
        self.log_path = path.join(tempfile.gettempdir(), 'scutie_sam_server.log')

    def command(self, choice: str) -> List[str]:
        conda = os.environ.get('CONDA_EXE', 'conda')
        cmd = [conda, 'run', '--no-capture-output', '-n', self.settings.env, 'python', '-m',
               'servers.sam_server', '--model', MODELS[choice]['model'],
               '--port', str(self.settings.port)]
        ckpt = self.settings.checkpoint_for(choice)
        if ckpt:
            cmd += ['--checkpoint', ckpt]
        return cmd

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def outdated(self, choice: str) -> bool:
        """Our server is running, but with other settings than it would start with now."""
        return self.running() and self.launched != self.command(choice)

    def start(self, choice: str) -> None:
        self.stop()
        self.launched = self.command(choice)
        log = open(self.log_path, 'w', encoding='utf-8')
        # own process group: stop() must reach python behind `conda run`
        self.proc = subprocess.Popen(self.launched, cwd=REPO_ROOT, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        log.close()

    def stop(self, timeout: float = 10.0) -> None:
        """Stop the whole process group; returns once the port and the GPU memory are free.

        ``conda run`` can exit before the server it launched, so waiting for it is not enough.
        """
        if self.proc is None:
            return
        pgid = self.proc.pid
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            if self._wait_group_exit(pgid, timeout):
                break
        self.proc.poll()
        self.proc = None
        self.launched = None

    def _wait_group_exit(self, pgid: int, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.proc.poll()  # reap our direct child, or the group would never look empty
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.05)
        return False

    def log_tail(self, n: int = 15) -> str:
        try:
            with open(self.log_path, encoding='utf-8', errors='replace') as fh:
                lines = [l for l in fh.read().splitlines() if 'Warning' not in l]
            return '\n'.join(lines[-n:])
        except OSError:
            return ''
