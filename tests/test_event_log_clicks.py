"""Click-session bookkeeping in MainController (fake controller; numpy is mocked in-process)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gui.event_log.bus import EventBus
from gui.event_log.listeners.provenance import ProvenanceTracker


def _mc_module():
    import gui.main_controller as mc  # lazy: see test_event_log_controller._mc
    return mc


class _Mask:
    """Stands in for the uint8 label mask: ``mask == obj`` yields that object's area."""

    def __init__(self, areas):
        self.areas = areas

    def __eq__(self, obj):
        return self.areas.get(obj, 0)


class _Fake:
    _METHODS = ('_log', '_log_capture', '_emit', '_click_ignored', '_start_click_session',
                '_end_click_session', '_curr_object_snapshot', '_emit_click', 'reset_this_interaction',
                'on_bbox_complete')

    def __getattr__(self, name):
        if name in self._METHODS:
            return getattr(_mc_module().MainController, name).__get__(self)
        raise AttributeError(name)

    def __init__(self, active=True):
        self.bus = EventBus()
        self.events = []
        self.bus.subscribe(self.events.append)
        if active:
            self.bus.start('s')
        self.provenance = ProvenanceTracker(None) if active else None
        if active:
            self.bus.subscribe(self.provenance)
        self._event_click_session = None
        self._event_click_via = 'direct'
        self._event_yolo_edit_pending = False
        self.curr_object, self.curr_ti = 2, 5
        self.curr_mask = _Mask({})
        self.negative_anchors = {}
        self.interaction = object()
        self.interacted_prob = object()
        self.click_ctrl = MagicMock()
        self.clicks = []
        self.gui = MagicMock()

    def complete_interaction(self):
        self.interaction = None

    def click_fn(self, action, x, y):
        self.clicks.append((action, x, y, self._event_click_via))


@pytest.fixture(autouse=True)
def _count_nonzero(monkeypatch):
    monkeypatch.setattr(_mc_module(), 'np', SimpleNamespace(count_nonzero=lambda v: v))


def _click(c, x=1.0, new_session=False, area_after=10):
    before = c._log_capture(c._curr_object_snapshot)
    c.curr_mask = _Mask({c.curr_object: area_after})
    c._log(lambda: c._emit_click(before, {'area_after_model': 12, 'suppressed_other_px': 3},
                                 x, 2.0, positive=True, latency_ms=4.0,
                                 new_session=new_session))


def _names(c):
    return [e['event'] for e in c.events]


def test_session_lifecycle_counts_clicks_and_classifies():
    c = _Fake()
    c.negative_anchors = {2: [(5, 0, 0), (5, 1, 1), (4, 2, 2)], 3: [(5, 9, 9)]}
    c._log(lambda: c._start_click_session(c.curr_object, c.curr_ti))
    _click(c, x=1.0, new_session=True)
    _click(c, x=3.0)
    c.reset_this_interaction(cause='frame_change')
    assert _names(c) == ['click_session_start', 'click', 'auto_negative_anchors', 'click',
                         'click_session_end']
    first, anchors, second, end = (c.events[i]['data'] for i in (1, 2, 3, 4))
    assert first['session_click_idx'] == 0 and second['session_click_idx'] == 1
    assert first['kind'] == 'first_annotation' and first['area_before'] == 0
    assert second['kind'] == 'refinement' and second['area_before'] == 10
    assert first['area_after_barrier'] == 10 and first['area_after_model'] == 12
    assert first['suppressed_other_px'] == 3 and first['via'] == 'direct'
    assert anchors == {'obj': 2, 'frame': 5, 'count': 2}
    assert c.events[2]['source'] == 'auto'
    assert end == {'obj': 2, 'frame': 5, 'cause': 'frame_change', 'n_clicks': 2}
    assert c.interaction is None and c.interacted_prob is None
    c.click_ctrl.unanchor.assert_called_once()


def test_reset_without_session_emits_nothing_and_default_cause_is_other():
    c = _Fake()
    c.reset_this_interaction()
    assert c.events == []
    c._log(lambda: c._start_click_session(1, 0))
    c.reset_this_interaction()
    assert c.events[-1]['data']['cause'] == 'other'
    assert c.events[-1]['data']['n_clicks'] == 0


def test_inactive_bus_computes_nothing_and_reset_behaves_the_same():
    c = _Fake(active=False)
    called = []
    assert c._log_capture(lambda: called.append(1)) is None
    _click(c)
    c.reset_this_interaction(cause='commit')
    assert called == [] and c.events == [] and c._event_click_session is None
    assert c.interaction is None and c.interacted_prob is None
    c.click_ctrl.unanchor.assert_called_once()


def test_capture_error_returns_none_and_click_is_skipped():
    c = _Fake()
    c.curr_object = 'bad'  # int() fails inside the capture
    assert c._log_capture(c._curr_object_snapshot) is None
    c._log(lambda: c._emit_click(None, None, 0, 0, positive=True, latency_ms=1.0,
                                 new_session=False))
    assert c.events == []


def test_bbox_complete_marks_click_and_logs_box():
    c = _Fake()
    c.on_bbox_complete(10.0, 10.0, 11.0, 30.0)  # 1 px wide: discarded
    c.on_bbox_complete(10.0, 10.0, 20.0, 30.0)
    assert [e['data']['discarded'] for e in c.events] == [True, False]
    assert c.clicks == [('left', 15.0, 20.0, 'bbox_center')]
    assert c._event_click_via == 'direct'


def test_bbox_via_resets_when_click_raises():
    c = _Fake(active=False)

    def boom(*a):
        raise RuntimeError('x')
    c.click_fn = boom
    with pytest.raises(RuntimeError):
        c.on_bbox_complete(0.0, 0.0, 10.0, 10.0)
    assert c._event_click_via == 'direct' and c.events == []


def test_click_ignored_event():
    c = _Fake()
    c._log(lambda: c._click_ignored('propagating', 3, 4))
    assert c.events[0]['event'] == 'click_ignored'
    assert c.events[0]['data'] == {'reason': 'propagating', 'x': 3.0, 'y': 4.0}
