"""Brush strokes, brush size, tool/mode/object selection, object added (audit only)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gui.event_log.bus import EventBus
from gui.event_log.listeners.provenance import ProvenanceTracker
from tests._real_python import run_real


def _mc_module():
    import gui.main_controller as mc  # lazy: tests/ritm/conftest.py un-mocks torch/numpy
    return mc


# ------------------------------------------------------------------ StrokeAccumulator (real numpy)
def test_stroke_accumulator_points_path_and_diff():
    out = run_real('''
import json
import numpy as np
from gui.event_log.stroke import StrokeAccumulator
before = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=np.uint8)
s = StrokeAccumulator(obj=2, frame=7, tool='brush', effective_erase=False, radius=3,
                      mask_before=before.copy(), t0=10.0)
s.add(0, 0); s.add(3, 4); s.add(3, 0)
after = before.copy()
after[0, 0] = 2; after[0, 2] = 2
d = s.finish(after, t1=12.5)
print(json.dumps(d))
''')
    assert out['n_points'] == 3
    assert out['path_px'] == 9.0  # 5 + 4
    assert out['duration_s'] == 2.5
    assert out['area_before'] == 0 and out['area_after'] == 2
    assert out['added_from_bg'] == 1 and out['taken_from'] == {'1': 1}
    assert out['removed'] == 0 and out['bbox'] == [0, 0, 2, 0]
    assert 'lost_to' not in out


def test_stroke_accumulator_single_point_has_zero_path():
    out = run_real('''
import json
import numpy as np
from gui.event_log.stroke import StrokeAccumulator
m = np.zeros((2, 2), dtype=np.uint8)
s = StrokeAccumulator(obj=1, frame=0, tool='eraser', effective_erase=True, radius=1,
                      mask_before=m.copy(), t0=1.0)
s.add(1, 1)
print(json.dumps(s.finish(m, t1=1.0)))
''')
    assert out['n_points'] == 1 and out['path_px'] == 0.0 and out['bbox'] is None


# ------------------------------------------------------------------ controller (fake, mocked numpy)
class _Mask:
    def __init__(self, tag='m'):
        self.tag = tag

    def copy(self):
        return _Mask(self.tag + '-copy')

    def __eq__(self, other):
        return MagicMock()

    def __setitem__(self, key, value):  # the eraser writes into the mask
        pass


class _Fake:
    _METHODS = ('_log', '_log_capture', '_emit', 'apply_brush', 'finish_brush_stroke',
                'on_slider_update', '_open_brush_stroke', '_close_brush_stroke', 'set_selection_tool',
                'set_app_mode', 'hit_number_key', 'on_add_object', 'on_object_dial_change', '_frame_changed',
                '_checkpoint_provenance')

    def __getattr__(self, name):
        if name in self._METHODS:
            return getattr(_mc_module().MainController, name).__get__(self)
        raise AttributeError(name)

    def __init__(self, active=True):
        self.bus = EventBus()
        self.events = []
        self.bus.subscribe(self.events.append)
        self.errors = []
        self.bus.on_error = self.errors.append
        if active:
            self.bus.start('s')
            self.provenance = ProvenanceTracker(None)
            self.bus.subscribe(self.provenance)
        else:
            self.provenance = None
        self._event_stroke = None
        self._event_frame_origin = self._event_frame_from = None
        self.curr_object, self.curr_ti = 2, 5
        self.curr_mask = _Mask()
        self.brush_size = 10
        self.selection_tool = 'brush'
        self.app_mode = 'annotation'
        self.curr_frame_dirty = False
        self.propagating = False
        self.num_objects = 3
        self.h, self.w = 4, 4
        self.device = 'cpu'
        self.curr_prob = None
        self.cfg = {}
        self.curr_image_np = MagicMock()
        self.gui = MagicMock()
        self.gui.tl_slider.value.return_value = 6
        self.res_man = MagicMock()
        self.click_ctrl = MagicMock()
        self.object_labels, self.object_models, self.object_sizes = {}, {}, {}
        self.object_references, self.object_inverted = {}, {}
        self.calls = []

    def _fast_vis_brush(self, *a):
        self.calls.append('vis')

    def save_current_mask(self):
        self.calls.append(('save', self.curr_ti))

    def load_current_image_mask(self):
        self.calls.append('load')
        self.curr_mask = _Mask('reloaded')

    def reset_this_interaction(self, cause='other'):
        self.calls.append(('reset', cause))

    def show_current_frame(self, *a, **k):
        pass

    def convert_current_image_mask_torch(self):
        pass

    def compose_current_im(self):
        pass

    def update_canvas(self):
        pass

    def complete_interaction(self):
        pass

    def _refresh_possible_connections_ui(self, obj):
        pass


@pytest.fixture
def diffs(monkeypatch):
    """Record (before, after, obj) passed to measure.edit_diff; return a fixed diff."""
    from gui.event_log import measure
    seen = []

    def fake_edit_diff(before, after, obj):
        seen.append((before.tag, after.tag, obj))
        return {'area_before': 1, 'area_after': 4, 'added_from_bg': 2, 'removed': 0,
                'taken_from': {3: 1}, 'lost_to': {}, 'bbox': [0, 0, 1, 1]}
    monkeypatch.setattr(measure, 'edit_diff', fake_edit_diff)
    monkeypatch.setattr(_mc_module(), 'index_numpy_to_one_hot_torch', MagicMock(), raising=False)
    return seen


def _names(c):
    return [e['event'] for e in c.events]


def test_stroke_closed_on_release(diffs):
    c = _Fake()
    c.apply_brush(1, 1, False)
    c.apply_brush(4, 5, False)
    assert c._event_stroke is not None and c.events == []
    c.finish_brush_stroke()
    assert _names(c) == ['brush_stroke']
    d = c.events[0]['data']
    assert d['closed_by'] == 'release' and d['n_points'] == 2 and d['path_px'] == 5.0
    assert d['obj'] == 2 and d['frame'] == 5 and d['tool'] == 'brush' and d['radius'] == 10
    assert d['effective_erase'] is False and d['taken_from'] == {3: 1}
    assert 'lost_to' not in d
    assert diffs == [('m-copy', 'm', 2)]  # snapshot before painting vs the final mask
    assert c._event_stroke is None and c.errors == []
    assert c.provenance.state(5, 2)['source'] == 'brush'


def test_stroke_closed_once_on_frame_change(diffs):
    c = _Fake()
    c.selection_tool = 'eraser'
    c.apply_brush(1, 1, False)  # right button inverts the eraser
    c.on_slider_update()
    c.finish_brush_stroke()
    assert _names(c) == ['brush_stroke', 'frame_changed']  # exactly one stroke, closed first
    d = c.events[0]['data']
    assert d['closed_by'] == 'frame_change' and d['frame'] == 5
    assert d['tool'] == 'eraser' and d['effective_erase'] is False
    assert diffs == [('m-copy', 'm', 2)]  # measured before the new frame's mask was loaded
    assert c.curr_ti == 6 and 'load' in c.calls and c.errors == []


def test_inactive_stroke_computes_nothing(diffs):
    c = _Fake(active=False)
    c.apply_brush(1, 1, True)
    c.on_slider_update()
    c.apply_brush(1, 1, True)
    c.finish_brush_stroke()
    assert c._event_stroke is None and c.events == [] and diffs == []
    assert c.curr_frame_dirty is False and ('save', 6) in c.calls


def test_apply_brush_without_mask_opens_no_stroke(diffs):
    c = _Fake()
    c.curr_mask = None
    c.apply_brush(1, 1, False)
    assert c._event_stroke is None


def test_tool_and_mode_changes_only_when_changed():
    c = _Fake()
    c.set_selection_tool('brush')
    c.set_selection_tool('eraser')
    c.set_app_mode('annotation')
    c.set_app_mode('bogus')
    c.set_app_mode('view')
    assert _names(c) == ['tool_changed', 'mode_changed']
    assert c.events[0]['data'] == {'old': 'brush', 'new': 'eraser'}
    assert c.events[1]['data'] == {'old': 'annotation', 'new': 'view'}
    assert c.selection_tool == 'eraser' and c.app_mode == 'view'


def test_object_selected_only_on_change_with_origin():
    c = _Fake()
    c.hit_number_key(2, origin='key')
    c.hit_number_key(3, origin='list')
    c.gui.object_dial.value.return_value = 1
    c.on_object_dial_change()
    c.hit_number_key(2)
    assert _names(c) == ['object_selected'] * 3
    assert [e['data'] for e in c.events] == [
        {'old': 2, 'new': 3, 'origin': 'list'}, {'old': 3, 'new': 1, 'origin': 'dial'},
        {'old': 1, 'new': 2, 'origin': 'other'}]
    assert c.curr_object == 2 and c.errors == []


def test_object_selected_auto_origin_is_auto_source():
    c = _Fake()
    c.hit_number_key(1, origin='auto')
    assert c.events[0]['source'] == 'auto'


def test_origin_is_keyword_only():
    """Qt signals (e.g. clicked(bool)) must never land a positional argument in ``origin``."""
    import inspect
    mc = _mc_module().MainController
    for fn in (mc.hit_number_key, mc.on_add_object):
        p = inspect.signature(fn).parameters['origin']
        assert p.kind is inspect.Parameter.KEYWORD_ONLY


def test_add_object_user_vs_auto(monkeypatch):
    monkeypatch.setattr(_mc_module(), 'torch', MagicMock())
    c = _Fake()
    c.on_add_object()
    assert _names(c) == ['object_added', 'object_selected']
    assert c.events[0]['data'] == {'obj': 4} and c.events[0]['source'] == 'user'
    assert c.events[1]['data'] == {'old': 2, 'new': 4, 'origin': 'auto'}
    c.on_add_object(origin='auto')
    assert _names(c)[2:] == ['object_selected']
    assert c.num_objects == 5 and c.curr_object == 5 and c.errors == []


# ------------------------------------------------------------------ brush size debounce
class _Timer:
    def __init__(self):
        self.running = False
        self.starts = 0

    def start(self):
        self.running = True
        self.starts += 1

    def stop(self):
        self.running = False


def _brush_log():
    from gui.event_log.brush_size import BrushSizeLog
    events, timer = [], _Timer()
    return BrushSizeLog(events.append, timer), events, timer


def test_brush_size_dial_burst_is_one_event_with_initial_old():
    log, events, timer = _brush_log()
    for old, new in ((10, 11), (11, 12), (12, 15)):
        log.dial_changed(old, new)
    assert events == [] and timer.running and timer.starts == 3
    log.flush()
    assert [(e.old, e.new, e.origin, e.NAME) for e in events] == [
        (10, 15, 'dial', 'brush_size_changed')]
    assert not timer.running
    log.flush()  # timer firing again with nothing pending
    assert len(events) == 1


def test_brush_size_dial_burst_back_to_start_emits_nothing():
    log, events, _ = _brush_log()
    log.dial_changed(10, 11)
    log.dial_changed(11, 10)
    log.flush()
    assert events == []


def test_brush_size_key_flushes_pending_dial_first():
    log, events, timer = _brush_log()
    log.dial_changed(10, 12)
    log.key_changed(12, 17)
    log.key_changed(200, 200)  # clamped at the limit: no change
    assert [(e.old, e.new, e.origin) for e in events] == [(10, 12, 'dial'), (12, 17, 'key')]
    assert not timer.running


def test_stroke_add_error_is_guarded(diffs):
    c = _Fake()
    c.apply_brush(1, 1, False)

    def boom(x, y):
        raise ValueError('bad')
    c._event_stroke.add = boom
    c.apply_brush(2, 2, False)  # must not raise into the GUI
    assert len(c.errors) == 1 and 'vis' in c.calls


def test_object_change_and_brush_end_the_click_interaction(diffs):
    """The next click must start from the mask on screen, not from the old interaction."""
    c = _Fake()
    c.hit_number_key(3)
    assert c.calls == [('reset', 'object_change')]
    c.calls.clear()
    c.apply_brush(1, 1, False)
    c.finish_brush_stroke()
    assert ('reset', 'brush') in c.calls
