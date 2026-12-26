import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

from gui.event_log import models
from gui.event_log.bus import EventBus
from gui.event_log.listeners.provenance import ProvenanceTracker


def _mc():
    # Imported lazily: tests/ritm/conftest.py un-mocks torch/numpy during collection.
    from gui.main_controller import MainController
    return MainController


def _snapshot(root):
    return sorted(os.path.join(d, n) for d, ds, fs in os.walk(root) for n in ds + fs)


class _FakeController:
    """Only the fields _init_event_log / on_app_closing read (pattern of test_clicks_persistence)."""

    _METHODS = ('_init_event_log', 'on_app_closing', '_log', '_log_capture', '_emit',
                '_refresh_model', '_env_info', '_on_app_state_changed', '_connect_app_signals',
                '_memory_params', '_flush_brush_size', '_close_brush_stroke',
                '_end_click_session')

    def __getattr__(self, name):
        if name in self._METHODS:
            return getattr(_mc(), name).__get__(self)
        raise AttributeError(name)

    def __init__(self, ws, weights):
        self.cfg = {'workspace': str(ws), 'event_log': True, 'weights': str(weights),
                    'amp': True, 'mem_every': 5,
                    'long_term': {'min_mem_frames': 5, 'max_mem_frames': 10,
                                  'max_num_tokens': 10000}}
        self.device = 'cpu'
        self.gui = MagicMock()
        self.res_man = SimpleNamespace(mask_dir=str(ws / 'masks'))
        self.length, self.h, self.w = 3, 4, 5
        self.num_objects = 2
        self.object_clicks = {1: {0: {}, 2: {}}, 2: {1: {}}}
        self.scale_factor = None
        self.click_ctrl = SimpleNamespace(
            describe=lambda: models.describe_ritm(str(weights), False, {'a': 1}, 'f-BRS-B', 'cpu'))
        self.curr_ti = 0
        self.curr_mask = None
        self.first_seen_calls = []
        self.bus = EventBus()
        self.provenance = None
        self._recorder = None
        self._model_ids = {}
        self._event_stroke = None
        self._event_click_session = None

    def _mask_first_seen(self, frame, mask):
        self.first_seen_calls.append(frame)


def _workspace(tmp_path, with_mask):
    ws = tmp_path / 'ws'
    (ws / 'masks').mkdir(parents=True)
    if with_mask:
        (ws / 'masks' / '00000.png').write_bytes(b'x')
    w = tmp_path / 'w.pth'
    w.write_bytes(b'abc')
    return ws, w


def _events(ws):
    lines = (ws / 'events.jsonl').read_text(encoding='utf-8').splitlines()
    return [json.loads(l) for l in lines]


def test_controller_inactive_writes_nothing(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=True)
    before = _snapshot(ws)
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    assert ctrl.bus.active is False
    assert _snapshot(ws) == before
    ctrl.gui.text.assert_called_once_with(
        'Event log inactive: workspace already has data without events.jsonl.')
    ctrl.on_app_closing('window_close')
    assert _snapshot(ws) == before
    assert ctrl.first_seen_calls == []


def test_controller_disabled_by_config_writes_nothing(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=False)
    before = _snapshot(ws)
    ctrl = _FakeController(ws, w)
    ctrl.cfg['event_log'] = False
    ctrl._init_event_log()
    ctrl.on_app_closing('window_close')
    assert ctrl.bus.active is False
    assert _snapshot(ws) == before


def test_controller_unreadable_masks_does_not_activate(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=True)
    os.chmod(ws / 'masks', 0)
    try:
        before = _snapshot(ws)
        ctrl = _FakeController(ws, w)
        ctrl._init_event_log()
        assert ctrl.bus.active is False
        assert _snapshot(ws) == before
    finally:
        os.chmod(ws / 'masks', 0o755)


def test_controller_new_workspace_emits_start_and_models(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=False)
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    assert ctrl.bus.active is True
    ev = _events(ws)
    assert [e['event'] for e in ev] == ['session_start', 'model_activated', 'model_activated']
    start = ev[0]['data']
    assert start['activation'] == 'new' and start['continuity'] == 'new'
    assert start['workspace'] == os.path.abspath(str(ws))
    assert (start['n_frames'], start['height'], start['width']) == (3, 4, 5)
    assert start['n_objects'] == 2 and start['n_masks_existing'] == 0
    assert start['n_click_frames_existing'] == 3
    assert 'python' in start['env'] and 'commit' in start['git']
    roles = {e['data']['role']: e['data'] for e in ev[1:]}
    assert set(roles) == {'propagator', 'clicker'}
    assert all(d['cause'] == 'startup' for d in roles.values())
    assert ev[0]['models'] == {'propagator': roles['propagator']['descriptor']['id'],
                               'clicker': roles['clicker']['descriptor']['id']}
    assert ctrl.first_seen_calls == [0]
    assert isinstance(ctrl.provenance, ProvenanceTracker)


def test_on_app_closing_idempotent(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=False)
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    ctrl.on_app_closing('window_close')
    ctrl.on_app_closing('about_to_quit')
    ev = _events(ws)
    ends = [e for e in ev if e['event'] == 'session_end']
    assert len(ends) == 1 and ends[0]['data'] == {'reason': 'window_close'}
    assert ctrl.bus.active is False


def test_continued_workspace_replays_provenance(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=True)
    old = {'v': 1, 'seq': 1, 'event': 'mask_first_seen', 'data': {'frame': 0, 'objs': [1]}}
    (ws / 'events.jsonl').write_text(json.dumps(old) + '\n', encoding='utf-8')
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    assert ctrl.bus.active is True
    assert ctrl.provenance.state(0, 1)['source'] == 'preexisting'
    assert ctrl.provenance.path == str(ws / 'provenance.json')
    ev = _events(ws)
    assert ev[0] == old and ev[1]['data']['activation'] == 'continued'
    ctrl.on_app_closing('window_close')
    saved = json.loads((ws / 'provenance.json').read_text(encoding='utf-8'))
    assert saved['entries']['0:1']['source'] == 'preexisting'


def test_refresh_model_emits_only_on_change(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=False)
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    same = ctrl.click_ctrl.describe()
    ctrl._log(lambda: ctrl._refresh_model(same, 'fast_mode'))
    fast = models.describe_ritm(str(w), True, {'a': 1}, 'NoBRS', 'cpu')
    ctrl._log(lambda: ctrl._refresh_model(fast, 'fast_mode'))
    ev = _events(ws)
    assert [e['data']['cause'] for e in ev if e['event'] == 'model_activated'] == \
        ['startup', 'startup', 'fast_mode']
    assert ev[-1]['models']['clicker'] == fast.id


def test_log_guard_never_raises(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=False)
    ctrl = _FakeController(ws, w)
    calls = []
    ctrl._log(lambda: calls.append(1))  # inactive: fn not called
    assert calls == []
    ctrl._init_event_log()

    def boom():
        raise ValueError('bad')

    ctrl._log(boom)
    ctrl._log(boom)
    assert ctrl.gui.text.call_count == 1


def test_mask_first_seen_emits_unknown_only(tmp_path, monkeypatch):
    import gui.main_controller as mc
    ws, w = _workspace(tmp_path, with_mask=False)
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    ctrl.provenance._set(4, 1, 'click')
    monkeypatch.setattr(mc.measure, 'areas', lambda mask: {1: 10, 3: 5})
    _mc()._mask_first_seen(ctrl, 4, object())
    monkeypatch.setattr(mc.measure, 'areas', lambda mask: {1: 10, 3: 5})
    _mc()._mask_first_seen(ctrl, 4, object())  # now known: no second event
    seen = [e for e in _events(ws) if e['event'] == 'mask_first_seen']
    assert len(seen) == 1
    assert seen[0]['source'] == 'auto' and seen[0]['data'] == {'frame': 4, 'objs': [3]}
    assert ctrl.provenance.state(4, 3)['source'] == 'preexisting'


def test_continued_workspace_saves_provenance_at_startup(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=True)
    old = {'v': 1, 'seq': 1, 'event': 'mask_first_seen', 'data': {'frame': 0, 'objs': [1]}}
    (ws / 'events.jsonl').write_text(json.dumps(old) + '\n', encoding='utf-8')
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    saved = json.loads((ws / 'provenance.json').read_text(encoding='utf-8'))
    assert saved['entries']['0:1']['source'] == 'preexisting'
    assert _events(ws)[1]['data']['max_mask_minus_log_s'] is not None


def test_new_workspace_startup_writes_no_provenance(tmp_path):
    ws, w = _workspace(tmp_path, with_mask=False)
    ctrl = _FakeController(ws, w)
    ctrl._init_event_log()
    assert not (ws / 'provenance.json').exists()
    assert _events(ws)[0]['data']['max_mask_minus_log_s'] is None
