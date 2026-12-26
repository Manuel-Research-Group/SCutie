import sys
import time

from gui.sam_server_manager import (REPO_ROOT, SamServerManager, SamServerSettings,
                                    expected_name)


def test_settings_from_cfg_merges_defaults_and_casts():
    s = SamServerSettings.from_cfg({'sam_server': {'env': 'x', 'port': '7300',
                                                   'sam3_checkpoint': None}})
    assert (s.env, s.port, s.autostart, s.sam3_checkpoint) == ('x', 7300, True, '')
    assert SamServerSettings.from_cfg({}).port == 7263
    assert s.url == 'http://127.0.0.1:7300'


def test_command_and_expected_names():
    s = SamServerSettings(env='sam3', port=7299)
    m = SamServerManager(s)
    cmd = m.command('SAM3')
    assert cmd[1:] == ['run', '--no-capture-output', '-n', 'sam3', 'python', '-m',
                       'servers.sam_server', '--model', 'sam3', '--port', '7299']
    cmd = m.command('SAM2.1')
    assert cmd[-2] == '--checkpoint' and cmd[-1].startswith(REPO_ROOT)
    assert expected_name('SAM3', s) == 'sam3'
    assert expected_name('SAM2.1', s) == 'sam2.1_hiera_large'
    s.sam3_checkpoint = '/abs/sam3.pt'
    assert m.command('SAM3')[-2:] == ['--checkpoint', '/abs/sam3.pt']


def test_start_stop_kills_the_whole_process_group(monkeypatch, tmp_path):
    m = SamServerManager(SamServerSettings())
    m.log_path = str(tmp_path / 'log.txt')
    # a parent that spawns a child, like `conda run` -> python
    script = ('import subprocess,sys,time; print("up", flush=True); '
              'subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); '
              'time.sleep(60)')
    monkeypatch.setattr(m, 'command', lambda choice: [sys.executable, '-c', script])
    m.start('SAM3')
    assert m.running() and not m.outdated('SAM3')
    monkeypatch.setattr(m, 'command', lambda choice: ['other settings'])
    assert m.outdated('SAM3')
    for _ in range(50):
        if 'up' in m.log_tail():
            break
        time.sleep(0.1)
    assert 'up' in m.log_tail()
    pid = m.proc.pid
    m.stop()
    assert not m.running() and not m.outdated('SAM3')
    import os
    try:
        os.killpg(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive
    m.stop()  # idempotent
