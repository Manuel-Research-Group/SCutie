import os

from gui.event_log import models, session


def _snapshot(root):
    return sorted(os.path.join(d, n) for d, ds, fs in os.walk(root) for n in ds + fs)


def test_should_activate_new_when_no_masks(tmp_path):
    assert session.should_activate(str(tmp_path)) == (True, 'new')
    (tmp_path / 'masks').mkdir()
    assert session.should_activate(str(tmp_path)) == (True, 'new')


def test_should_activate_existing_data(tmp_path):
    (tmp_path / 'masks').mkdir()
    (tmp_path / 'masks' / '00000.png').write_bytes(b'x')
    before = _snapshot(tmp_path)
    assert session.should_activate(str(tmp_path)) == (False, 'existing_data')
    assert _snapshot(tmp_path) == before


def test_should_activate_continued(tmp_path):
    (tmp_path / 'masks').mkdir()
    (tmp_path / 'masks' / '00000.png').write_bytes(b'x')
    (tmp_path / 'events.jsonl').write_text('')
    assert session.should_activate(str(tmp_path)) == (True, 'continued')


def _ritm(tmp_path, fast):
    w = tmp_path / 'w.pth'
    w.write_bytes(b'abc')
    return models.describe_ritm(str(w), fast, {'a': 1}, 'basic', 'cpu')


def test_descriptor_id_changes_with_config(tmp_path):
    a, b = _ritm(tmp_path, True), _ritm(tmp_path, False)
    assert a.id != b.id
    assert a.id == _ritm(tmp_path, True).id
    assert a.id.startswith('ritm-')


def test_describe_cutie_accepts_mapping(tmp_path):
    w = tmp_path / 'c.pth'
    w.write_bytes(b'abc')
    cfg = {'weights': str(w), 'model': {'x': 1}, 'long_term': {'a': 2}, 'amp': True}
    d = models.describe_cutie(cfg, 'cpu')
    assert d.role == 'propagator' and d.config['long_term'] == {'a': 2}
    assert d.to_dict()['id'] == d.id


def test_file_sha256_known_value(tmp_path):
    p = tmp_path / 'f'
    p.write_bytes(b'abc')
    assert models.file_sha256(str(p)) == \
        'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'


def test_log_continuity_gap(tmp_path):
    log = tmp_path / 'events.jsonl'
    assert session.log_continuity(str(log), str(tmp_path)) == 'new'
    log.write_text('')
    m = tmp_path / '00000.png'
    m.write_bytes(b'x')
    os.utime(log, (1000, 1000))
    os.utime(m, (2000, 2000))
    assert session.log_continuity(str(log), str(tmp_path)) == 'gap'
    os.utime(m, (500, 500))
    assert session.log_continuity(str(log), str(tmp_path)) == 'continued'


def test_git_info_outside_repo(tmp_path):
    info = session.git_info(str(tmp_path))
    assert info['commit'] is None


def test_glob_metacharacters_in_workspace_path(tmp_path):
    ws = tmp_path / 'ws[1]*?'
    (ws / 'masks').mkdir(parents=True)
    (ws / 'masks' / '00000.png').write_bytes(b'x')
    assert session.should_activate(str(ws)) == (False, 'existing_data')
    log = ws / 'events.jsonl'
    log.write_text('')
    os.utime(log, (1000, 1000))
    os.utime(ws / 'masks' / '00000.png', (2000, 2000))
    assert session.log_continuity(str(log), str(ws / 'masks')) == 'gap'


def test_should_activate_unreadable_masks(tmp_path):
    (tmp_path / 'masks').mkdir()
    (tmp_path / 'masks' / '00000.png').write_bytes(b'x')
    os.chmod(tmp_path / 'masks', 0)
    try:
        assert session.should_activate(str(tmp_path)) == (False, 'unreadable')
    finally:
        os.chmod(tmp_path / 'masks', 0o755)


def test_should_activate_masks_not_a_directory(tmp_path):
    (tmp_path / 'masks').write_bytes(b'x')
    assert session.should_activate(str(tmp_path)) == (True, 'new')


def test_count_mask_pngs(tmp_path):
    assert session.count_mask_pngs(str(tmp_path / 'missing')) == 0
    (tmp_path / '00000.png').write_bytes(b'x')
    (tmp_path / 'notes.txt').write_bytes(b'x')
    assert session.count_mask_pngs(str(tmp_path)) == 1


class _Seq:
    """Non-list Sequence (stands in for omegaconf ListConfig)."""
    def __init__(self, *items):
        self._items = items

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        return self._items[i]


def test_describe_cutie_plain_sequences(tmp_path):
    import collections.abc
    import json
    collections.abc.Sequence.register(_Seq)
    w = tmp_path / 'c.pth'
    w.write_bytes(b'abc')
    d = models.describe_cutie({'weights': str(w), 'model': {'dims': _Seq(1, 2)}}, 'cpu')
    assert d.config['model']['dims'] == [1, 2]
    json.dumps(d.to_dict())


def test_log_continuity_tolerates_late_async_saves(tmp_path):
    log = tmp_path / 'events.jsonl'
    log.write_text('')
    m = tmp_path / '00000.png'
    m.write_bytes(b'x')
    os.utime(log, (1000, 1000))
    os.utime(m, (1030, 1030))  # within the 30 s tolerance
    assert session.log_continuity(str(log), str(tmp_path)) == 'continued'
    assert session.max_mask_minus_log_s(str(log), str(tmp_path)) == 30.0
    os.utime(m, (1031, 1031))
    assert session.log_continuity(str(log), str(tmp_path)) == 'gap'
    os.utime(m, (400, 400))
    assert session.max_mask_minus_log_s(str(log), str(tmp_path)) == -600.0


def test_max_mask_minus_log_none_without_log_or_masks(tmp_path):
    log = tmp_path / 'events.jsonl'
    assert session.max_mask_minus_log_s(str(log), str(tmp_path)) is None
    log.write_text('')
    assert session.max_mask_minus_log_s(str(log), str(tmp_path)) is None


def _git_repo(tmp_path):
    import subprocess
    repo = tmp_path / 'repo'
    repo.mkdir()
    run = lambda *a: subprocess.run(['git', '-C', str(repo), *a], check=True,
                                    capture_output=True)
    run('init', '-q')
    (repo / 'a.txt').write_text('a')
    run('add', 'a.txt')
    run('-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-qm', 'init')
    return repo


def test_git_info_untracked_only_has_status_hash(tmp_path):
    repo = _git_repo(tmp_path)
    clean = session.git_info(str(repo))
    assert clean['dirty'] is False and clean['status_sha256'] is None
    (repo / 'new1.py').write_text('x')
    one = session.git_info(str(repo))
    assert one['dirty'] is True and one['status_sha256'] is not None
    (repo / 'new2.py').write_text('x')
    two = session.git_info(str(repo))
    assert one['diff_sha256'] == two['diff_sha256']  # untracked files are not in `git diff`
    assert one['status_sha256'] != two['status_sha256']
