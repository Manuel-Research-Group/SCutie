"""Propagation runs, per-frame records, reference commits and memory ops (audit only).

The Cutie loop itself cannot run under the in-process mocks: the handlers' branches and the
helpers it calls are tested on a fake controller (real methods, unbound).
"""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gui.event_log.bus import EventBus
from gui.event_log.events import (MemoryCleared, MemoryParamsChanged, PropagationEnded,
                                  PropagationFrame, PropagationPauseRequested,
                                  PropagationStarted, ReferenceCommitted)
from gui.event_log.listeners.provenance import ProvenanceTracker

from tests._real_python import run_real


def _mc_module():
    import gui.main_controller as mc  # lazy: tests/ritm/conftest.py un-mocks torch/numpy
    return mc


# ------------------------------------------------------------------ event data()
def test_propagation_frame_data_is_json_serializable():
    objects = {'1': {'area_before': 10, 'area_after': 12, 'iou': 0.8},
               '3': {'area_before': None, 'area_after': 0, 'iou': None}}
    e = PropagationFrame(run_id='abcd1234-1', frame=7, idx=2, objects=objects, preserved_px=5,
                         conflict_px=1, overwrote_corrected=[1], ms=12.5)
    assert e.NAME == 'propagation_frame' and e.source == 'auto'
    d = e.data()
    assert d == {'run_id': 'abcd1234-1', 'frame': 7, 'idx': 2, 'objects': objects,
                 'preserved_px': 5, 'conflict_px': 1, 'overwrote_corrected': [1], 'ms': 12.5}
    assert json.loads(json.dumps(d)) == d


def test_propagation_frame_feeds_provenance():
    p = ProvenanceTracker(None)
    e = PropagationFrame(run_id='r-1', frame=4, idx=1,
                         objects={'1': {'area_before': 0, 'area_after': 9, 'iou': 0.0},
                                  '2': {'area_before': 3, 'area_after': 0, 'iou': 0.0}},
                         preserved_px=0, conflict_px=0, overwrote_corrected=[], ms=1.0)
    p({'event': e.NAME, 'data': e.data()})
    assert p.state(4, 1)['source'] == 'propagated' and p.state(4, 1)['run_id'] == 'r-1'
    assert p.state(4, 2) is None


def test_other_propagation_events_data():
    e = PropagationStarted(run_id='r-1', start_frame=3, direction='forward', mode='single',
                           single_obj=2, active_objects=[1, 2], polyline_objects=[2],
                           processor_recreated=False, sensory_cleared=True,
                           trigger='forward_selected')
    assert e.NAME == 'propagation_started' and e.source == 'user'
    assert e.data()['trigger'] == 'forward_selected' and e.data()['single_obj'] == 2
    e = ReferenceCommitted(frame=3, objects=[1], perm_tokens_before=0, perm_tokens_after=10,
                           implicit=True, source='auto')
    assert e.NAME == 'reference_committed' and e.source == 'auto'
    assert e.data() == {'frame': 3, 'objects': [1], 'perm_tokens_before': 0,
                        'perm_tokens_after': 10, 'implicit': True}
    e = PropagationEnded(run_id='r-1', end_frame=9, n_frames=6, duration_s=1.5,
                         reason='video_boundary')
    assert e.NAME == 'propagation_ended' and e.source == 'auto'
    e = PropagationPauseRequested(run_id='r-1', key='on_forward_propagation')
    assert e.NAME == 'propagation_pause_requested'
    assert e.data() == {'run_id': 'r-1', 'key': 'on_forward_propagation'}
    e = MemoryCleared(kind='non_permanent', tokens_before={'perm': 1, 'work': 2, 'long': None})
    assert e.NAME == 'memory_cleared'
    e = MemoryParamsChanged(params={'mem_every': 5})
    assert e.NAME == 'memory_params_changed' and e.data() == {'params': {'mem_every': 5}}


# ------------------------------------------------------------------ fake controller
class _Store:
    """KeyValueMemoryStore stand-in: perm_end_pt is a defaultdict in Cutie."""

    def __init__(self, perm=None, size=0):
        self.perm_end_pt = {} if perm is None else {0: perm}
        self._size = size

    def perm_size(self, bucket):
        return self.perm_end_pt[bucket]

    def size(self, bucket):
        return self._size


class _Fake:
    _METHODS = ('_log', '_log_capture', '_emit', 'on_forward_propagation',
                'on_backward_propagation', 'on_propagate_forward_selected',
                '_propagation_pause_requested', '_propagation_flags', '_propagation_started',
                '_propagation_frame_record', '_propagation_ended', '_checkpoint_provenance', '_reference_committed',
                '_tokens_or_none', '_perm_tokens', '_memory_tokens', '_memory_params', '_memory_params_changed',
                'on_clear_memory', 'on_clear_non_permanent_memory', 'update_config')

    def __getattr__(self, name):
        if name in self._METHODS:
            return getattr(_mc_module().MainController, name).__get__(self)
        raise AttributeError(name)

    def __init__(self, active=True):
        self.bus = EventBus()
        self.events = []
        self.bus.subscribe(self.events.append)
        self.provenance = ProvenanceTracker(None)
        if active:
            self.bus.start('0123456789abcdef')
            self.bus.subscribe(self.provenance)
        self.gui = MagicMock()
        self.propagating = False
        self.propagate_direction = 'none'
        self.curr_object, self.curr_ti, self.num_objects = 2, 5, 3
        self.single_object_propagation = None
        self.negative_anchors = {}
        self._event_run = None
        self._event_run_n = 0
        self._event_trigger = None
        self._event_pause_requested = False
        self._event_memory_params = None
        self.processor = SimpleNamespace(memory=SimpleNamespace(work_mem=_Store(4, 10)))
        self.active_propagator = 'Cutie'
        self.propagate_calls = []

    def on_propagate(self):
        self.propagate_calls.append((self.propagate_direction, self._event_trigger))

    def on_next_frame(self):
        pass

    def on_prev_frame(self):
        pass


def _names(c):
    return [e['event'] for e in c.events]


@pytest.mark.parametrize('handler', ['on_forward_propagation', 'on_backward_propagation',
                                     'on_propagate_forward_selected'])
def test_propagation_start_only_in_start_branch(handler):
    c = _Fake()
    c.propagating = True
    c._event_run = {'run_id': '01234567-1'}
    getattr(c, handler)()
    assert c.propagating is False and c.propagate_direction == 'none'
    assert c.propagate_calls == []
    assert _names(c) == ['propagation_pause_requested']
    assert c.events[0]['data'] == {'run_id': '01234567-1', 'key': handler}
    assert c._event_pause_requested is True


@pytest.mark.parametrize('handler,direction,trigger', [
    ('on_forward_propagation', 'forward', 'forward'),
    ('on_backward_propagation', 'backward', 'backward'),
])
def test_start_branch_records_trigger_and_emits_nothing_itself(handler, direction, trigger):
    c = _Fake()
    getattr(c, handler)()
    assert c.propagate_calls == [(direction, trigger)]
    assert c.events == []


def test_pause_with_inactive_bus_behaves_the_same():
    c = _Fake(active=False)
    c.propagating = True
    c.on_forward_propagation()
    assert c.propagating is False and c.propagate_direction == 'none'
    assert c.events == [] and c._event_pause_requested is False


class _Ids:
    def __init__(self, ids):
        self.ids = ids

    def tolist(self):
        return list(self.ids)


def _start(c, flags=None):
    c.active_prop_objects = _Ids([0, 1, 3])
    c._last_propagation_num_objects = 3
    c._log(lambda: c._propagation_started(flags or c._propagation_flags()))


def test_propagation_started_fields_and_run_id():
    c = _Fake()
    c.curr_ti = 0
    c.propagate_direction = 'forward'
    c._event_trigger = 'forward'
    c._event_pause_requested = True  # stale flag from an earlier run is reset
    c.negative_anchors = {3: [(5, 1, 1)], 1: []}
    _start(c)
    assert _names(c) == ['propagation_started']
    assert c.events[0]['data'] == {
        'run_id': '01234567-1', 'start_frame': 0, 'direction': 'forward', 'mode': 'all',
        'single_obj': None, 'active_objects': [1, 3], 'polyline_objects': [3],
        'processor_recreated': False, 'sensory_cleared': True, 'trigger': 'forward'}
    assert c._event_run['objects'] == [1, 3] and c._event_run['perm_before'] == 4
    assert c._event_trigger is None and c._event_pause_requested is False
    c.single_object_propagation = 3
    c.num_objects = 4  # differs from _last_propagation_num_objects -> processor recreated
    _start(c)
    d = c.events[1]['data']
    assert d['run_id'] == '01234567-2' and d['mode'] == 'single' and d['single_obj'] == 3
    assert d['processor_recreated'] is True and d['sensory_cleared'] is True
    assert d['trigger'] == 'other'
    assert c._event_run['objects'] == [3]


def test_implicit_and_manual_reference_commit():
    c = _Fake()
    _start(c)
    c.processor.memory.work_mem.perm_end_pt[0] = 9
    run = c._event_run
    c._log(lambda: c._reference_committed(run['perm_before'], run['active'], implicit=True))
    c._log(lambda: c._reference_committed(9, [2], implicit=False))
    assert [(e['event'], e['source'], e['data']) for e in c.events[1:]] == [
        ('reference_committed', 'auto', {'frame': 5, 'objects': [1, 3], 'perm_tokens_before': 4,
                                         'perm_tokens_after': 9, 'implicit': True}),
        ('reference_committed', 'user', {'frame': 5, 'objects': [2], 'perm_tokens_before': 9,
                                         'perm_tokens_after': 9, 'implicit': False})]


def test_perm_tokens_does_not_insert_into_cutie_defaultdict():
    c = _Fake()
    store = _Store(None, 0)
    c.processor = SimpleNamespace(memory=SimpleNamespace(work_mem=store))
    assert c._perm_tokens() == 0 and store.perm_end_pt == {}
    c.processor = SimpleNamespace()  # no memory attribute
    assert c._perm_tokens() is None
    assert c._memory_tokens() == {'perm': None, 'work': None, 'long': None}


def test_propagation_frame_record(monkeypatch):
    mc = _mc_module()
    changes = {1: {'area_before': 10, 'area_after': 10, 'iou': 1.0},
               3: {'area_before': 8, 'area_after': 6, 'iou': 0.5},
               4: {'area_before': 5, 'area_after': 0, 'iou': None}}
    seen = {}

    def object_changes(before, after, objs):
        seen['args'] = (before, after, objs)
        return {o: changes[o] for o in objs}
    monkeypatch.setattr(mc, 'measure', SimpleNamespace(object_changes=object_changes))
    monkeypatch.setattr(mc, 'time', SimpleNamespace(perf_counter=lambda: 10.5))
    c = _Fake()
    c._event_run = {'run_id': '01234567-1', 'objects': [1, 3, 4]}
    c.curr_mask = 'after'
    c.curr_ti = 6
    for obj in (1, 3, 4):  # all manually corrected; 1 kept intact
        c.provenance._set(6, obj, 'brush')
    c._log(lambda: c._propagation_frame_record(2, 'before', 7, 1, 10.0))
    assert seen['args'] == ('before', 'after', [1, 3, 4])
    ev = c.events[-1]
    assert ev['event'] == 'propagation_frame' and ev['source'] == 'auto'
    assert ev['data'] == {
        'run_id': '01234567-1', 'frame': 6, 'idx': 2,
        'objects': {'1': changes[1], '3': changes[3], '4': changes[4]},
        'preserved_px': 7, 'conflict_px': 1, 'overwrote_corrected': [3, 4], 'ms': 500.0}
    # the tracker took the frame over: 1 and 3 propagated, 4 has no pixels left -> cleared
    assert c.provenance.state(6, 1)['source'] == 'propagated'
    assert c.provenance.state(6, 4)['source'] == 'cleared'
    assert not c.provenance.is_manually_edited(6, 4)


def test_propagation_frame_record_real_measure():
    out = run_real(
        'import json, numpy as np\n'
        'from gui.event_log import measure\n'
        'b = np.zeros((4, 4), np.uint8); b[0, :2] = 1\n'
        'a = np.zeros((4, 4), np.uint8); a[0, :3] = 1; a[3, 3] = 2\n'
        'ch = measure.object_changes(b, a, [1, 2])\n'
        'print(json.dumps({str(o): v for o, v in ch.items()}))\n')
    assert out == {'1': {'area_before': 2, 'area_after': 3, 'iou': 2 / 3},
                   '2': {'area_before': 0, 'area_after': 1, 'iou': 0.0}}


@pytest.mark.parametrize('pause,exit_reason,expected', [
    (True, 'loader_exhausted', 'user_paused'),
    (True, 'video_boundary', 'user_paused'),
    (False, 'yolo_new_object', 'yolo_new_object'),
    (False, 'video_boundary', 'video_boundary'),
    (False, 'loader_exhausted', 'loader_exhausted'),
])
def test_end_reason_resolution(pause, exit_reason, expected):
    assert _mc_module()._propagation_end_reason(pause, exit_reason) == expected


def test_propagation_ended(monkeypatch):
    mc = _mc_module()
    monkeypatch.setattr(mc, 'time', SimpleNamespace(perf_counter=lambda: 12.0))
    c = _Fake()
    c._event_run = {'run_id': '01234567-1', 't0': 10.0}
    c._event_pause_requested = True
    c.curr_ti = 9
    c._log(lambda: c._propagation_ended(4, 'loader_exhausted'))
    assert c.events[-1]['data'] == {'run_id': '01234567-1', 'end_frame': 9, 'n_frames': 4,
                                    'duration_s': 2.0, 'reason': 'user_paused'}
    assert c._event_run is None and c._event_pause_requested is False


def test_memory_cleared_logs_tokens_before():
    c = _Fake()
    c.device = 'cpu'
    c.cfg = {}

    def clear():
        c.processor.memory.work_mem = _Store(None, 0)
    c.processor.clear_memory = clear
    c.processor.clear_non_permanent_memory = clear
    c.processor.update_config = lambda cfg: None
    c.update_gpu_gauges = c.update_memory_gauges = lambda: None
    c.on_clear_memory()
    c.processor.memory.work_mem = _Store(4, 10)
    c.on_clear_non_permanent_memory()
    assert [(e['event'], e['data']) for e in c.events] == [
        ('memory_cleared', {'kind': 'all', 'tokens_before': {'perm': 4, 'work': 6, 'long': None}}),
        ('memory_cleared', {'kind': 'non_permanent',
                            'tokens_before': {'perm': 4, 'work': 6, 'long': None}})]


def test_memory_params_changed_only_on_difference(monkeypatch):
    mc = _mc_module()
    monkeypatch.setattr(mc, 'open_dict', lambda cfg: __import__('contextlib').nullcontext())
    c = _Fake()
    c.initialized = True
    c.device = 'cpu'
    c.cfg = _Cfg()
    c.processor.update_config = lambda cfg: None
    c._refresh_model = lambda d, cause: None
    monkeypatch.setattr(mc, 'describe_cutie', lambda cfg, dev: None)
    for name, v in (('work_mem_min', 5), ('work_mem_max', 10), ('long_mem_max', 10000),
                    ('mem_every_box', 5)):
        getattr(c.gui, name).value.return_value = v
    c._event_memory_params = c._memory_params()
    c.update_config()  # same values: nothing
    c.gui.mem_every_box.value.return_value = 3
    c.update_config()
    c.update_config()
    assert [(e['event'], e['data']) for e in c.events] == [
        ('memory_params_changed', {'params': {'min_mem_frames': 5, 'max_mem_frames': 10,
                                              'max_num_tokens': 10000, 'mem_every': 3}})]


class _Cfg(dict):
    """Minimal DictConfig stand-in: item and attribute access."""

    def __init__(self):
        super().__init__(long_term={'min_mem_frames': 5, 'max_mem_frames': 10,
                                    'max_num_tokens': 10000}, mem_every=5)

    def __getattr__(self, name):
        return self[name]


def test_propagation_end_saves_provenance(tmp_path):
    import json as _json
    c = _Fake()
    c.provenance.path = str(tmp_path / 'provenance.json')
    c._event_run = {'run_id': '01234567-1', 't0': None}
    c.provenance._set(6, 1, 'propagated', '01234567-1')
    c._log(lambda: c._propagation_ended(1, 'video_boundary'))
    saved = _json.loads((tmp_path / 'provenance.json').read_text(encoding='utf-8'))
    assert saved['entries']['6:1']['source'] == 'propagated'
