"""Clears, object removal, undo, polylines, imports and attribute changes (audit only)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gui.event_log.bus import EventBus
from gui.event_log.events import (ExclusionPolygonApplied, FrameCleared, LayerImported,
                                  MaskImported, ObjectAttributeChanged, ObjectFrameCleared,
                                  ObjectRemoved, PolylineApplied, PolylineCleared,
                                  PolylineVertexAdded, Undo)
from gui.event_log.listeners.provenance import ProvenanceTracker

DIFF = {'area_before': 10, 'area_after': 4, 'added_from_bg': 0, 'removed': 6,
        'taken_from': {}, 'lost_to': {}, 'bbox': [1, 2, 3, 4]}
NO_DIFF = {k: None for k in DIFF}


def _mc_module():
    import gui.main_controller as mc  # lazy: tests/ritm/conftest.py un-mocks torch/numpy
    return mc


# ------------------------------------------------------------------ event data()
def test_clear_events_data():
    e = FrameCleared(frame=3, px_by_obj={1: 10, 2: 5}, clicks_by_obj={1: {'pos': 2, 'neg': 1}})
    assert e.NAME == 'frame_cleared' and e.source == 'user'
    assert e.data() == {'frame': 3, 'px_by_obj': {1: 10, 2: 5},
                        'clicks_by_obj': {1: {'pos': 2, 'neg': 1}}}
    e = ObjectFrameCleared(obj=2, frame=3, px_removed=5)
    assert e.NAME == 'object_frame_cleared'
    assert e.data() == {'obj': 2, 'frame': 3, 'px_removed': 5}


def test_object_removed_and_undo_data():
    e = ObjectRemoved(obj=4, frames=[1, 2], px_by_frame={1: 7, 2: 9},
                      clicks_snapshot={1: {'pos': [[1, 2]], 'neg': [], 'dims': None}},
                      cancelled_at=None, undo_backup_discarded=3)
    assert e.NAME == 'object_removed' and e.source == 'user'
    assert e.data() == {'obj': 4, 'frames': [1, 2], 'px_by_frame': {1: 7, 2: 9},
                        'clicks_snapshot': {1: {'pos': [[1, 2]], 'neg': [], 'dims': None}},
                        'cancelled_at': None, 'undo_backup_discarded': 3, 'failed': False}
    e = Undo(result='restored', obj=4, n_frames=2, seconds_since_remove=1.5)
    assert e.NAME == 'undo'
    assert e.data() == {'result': 'restored', 'obj': 4, 'n_frames': 2,
                        'seconds_since_remove': 1.5}


def test_polyline_events_data():
    e = PolylineVertexAdded(obj=1, frame=2, x=3.0, y=4.0, n=5)
    assert e.NAME == 'polyline_vertex_added'
    assert e.data() == {'obj': 1, 'frame': 2, 'x': 3.0, 'y': 4.0, 'n': 5}
    e = PolylineCleared(obj=1, n_vertices=3, frames=[0, 2])
    assert e.NAME == 'polyline_cleared'
    assert e.data() == {'obj': 1, 'n_vertices': 3, 'frames': [0, 2]}
    e = PolylineApplied(obj=1, frame=2, **DIFF)
    assert e.NAME == 'polyline_applied'
    assert e.data() == {'obj': 1, 'frame': 2, **DIFF}
    e = ExclusionPolygonApplied(obj=1, frame=2, n_vertices=4, ok=True, **DIFF)
    assert e.NAME == 'exclusion_polygon_applied'
    assert e.data() == {'obj': 1, 'frame': 2, 'n_vertices': 4, 'ok': True, **DIFF}
    rejected = ExclusionPolygonApplied(obj=1, frame=2, n_vertices=2, ok=False)
    assert rejected.data() == {'obj': 1, 'frame': 2, 'n_vertices': 2, 'ok': False, **NO_DIFF}


def test_import_and_attribute_events_data():
    e = MaskImported(file='/a/m.png', frames=[3], objs=[1, 2])
    assert e.NAME == 'mask_imported'
    assert e.data() == {'file': '/a/m.png', 'frames': [3], 'objs': [1, 2], 'objs_before': None}
    e = LayerImported(file='/a/l.png')
    assert e.NAME == 'layer_imported' and e.data() == {'file': '/a/l.png'}
    e = ObjectAttributeChanged(obj=2, field='size', old=None, new='DN50')
    assert e.NAME == 'object_attribute_changed'
    assert e.data() == {'obj': 2, 'field': 'size', 'old': None, 'new': 'DN50'}


def test_provenance_ignores_rejected_exclusion_polygon():
    p = ProvenanceTracker(None)
    p({'event': 'exclusion_polygon_applied',
       'data': ExclusionPolygonApplied(obj=1, frame=2, n_vertices=2, ok=False).data()})
    assert p.state(2, 1) is None
    p({'event': 'exclusion_polygon_applied',
       'data': ExclusionPolygonApplied(obj=1, frame=2, n_vertices=3, ok=True, **DIFF).data()})
    assert p.state(2, 1)['source'] == 'exclusion_polygon'


# ------------------------------------------------------------------ fake controller
class _Fake:
    _METHODS = ('_log', '_log_capture', '_emit', 'on_undo_delete', 'on_clear_polyline',
                'on_label_changed', 'on_model_changed', 'on_size_changed',
                'on_reference_changed', 'on_inverted_changed', '_attribute_before',
                '_attribute_changed', '_object_removal_cancelled', '_object_removed',
                '_undo_logged', 'on_import_layer', '_layer_imported', 'on_import_mask')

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
        self.gui = MagicMock()
        self.curr_object, self.curr_ti = 2, 5
        self.last_deleted_info = None
        self._event_removed_at = None
        self.negative_anchors = {}
        self.tracked_points, self.tracked_visibility = {}, {}
        self.object_labels, self.object_models, self.object_sizes = {}, {}, {}
        self.object_references, self.object_inverted = {}, {}
        self.overlay_layer = None
        self.saved = []

    def save_polylines(self):
        self.saved.append('polylines')

    def save_labels(self):
        self.saved.append('labels')

    def save_models(self):
        self.saved.append('models')

    def save_sizes(self):
        self.saved.append('sizes')

    def save_references(self):
        self.saved.append('references')

    def save_inverted(self):
        self.saved.append('inverted')


def _data(c):
    return [(e['event'], e['data']) for e in c.events]


def test_undo_without_backup_logs_nothing_to_undo():
    c = _Fake()
    c.on_undo_delete()
    c.gui.text.assert_called_once_with('Nothing to undo.')
    assert _data(c) == [('undo', {'result': 'nothing_to_undo', 'obj': None, 'n_frames': 0,
                                  'seconds_since_remove': None})]


def test_undo_inactive_bus_emits_nothing():
    c = _Fake(active=False)
    c.on_undo_delete()
    c.gui.text.assert_called_once_with('Nothing to undo.')
    assert c.events == []


def test_undo_seconds_since_remove(monkeypatch):
    mc = _mc_module()
    monkeypatch.setattr(mc, 'time', SimpleNamespace(monotonic=lambda: 110.0))
    c = _Fake()
    c._event_removed_at = 100.0
    c._log(lambda: c._undo_logged('restored', {'id': 4, 'frames_affected': [1, 2, 3]}))
    assert _data(c) == [('undo', {'result': 'restored', 'obj': 4, 'n_frames': 3,
                                  'seconds_since_remove': 10.0})]
    assert c._event_removed_at is None


def test_object_removed_and_cancelled(monkeypatch):
    mc = _mc_module()
    monkeypatch.setattr(mc, 'time', SimpleNamespace(monotonic=lambda: 42.0))
    c = _Fake()
    c._log(lambda: c._object_removal_cancelled(3, 'gui_dialog'))
    before = {'px_by_frame': {1: 7}, 'clicks_snapshot': None, 'undo_backup_discarded': None}
    c._log(lambda: c._object_removed(3, [1], before))
    assert _data(c) == [
        ('object_removed', {'obj': 3, 'frames': [], 'px_by_frame': {}, 'clicks_snapshot': None,
                            'cancelled_at': 'gui_dialog', 'undo_backup_discarded': None,
                            'failed': False}),
        ('object_removed', {'obj': 3, 'frames': [1], 'px_by_frame': {1: 7},
                            'clicks_snapshot': None, 'cancelled_at': None,
                            'undo_backup_discarded': None, 'failed': False})]
    assert c._event_removed_at == 42.0


def test_clear_polyline_logs_vertices_and_frames():
    c = _Fake()
    c.negative_anchors = {2: [(5, 1, 1), (3, 2, 2), (5, 3, 3)], 4: [(0, 0, 0)]}
    c.on_clear_polyline()
    assert c.negative_anchors == {4: [(0, 0, 0)]} and c.saved == ['polylines']
    assert _data(c) == [('polyline_cleared', {'obj': 2, 'n_vertices': 3, 'frames': [3, 5]})]


@pytest.mark.parametrize('handler,widget,attrs,field,save', [
    ('on_label_changed', 'object_label_edit', 'object_labels', 'label', 'labels'),
    ('on_model_changed', 'object_model_edit', 'object_models', 'model', 'models'),
    ('on_size_changed', 'object_size_edit', 'object_sizes', 'size', 'sizes'),
])
def test_text_attribute_changes(handler, widget, attrs, field, save):
    c = _Fake()
    edit = getattr(c.gui, widget)
    edit.text.return_value = 'abc'
    getattr(c, handler)()
    getattr(c, handler)()  # same value again (editingFinished on focus-out): no event
    edit.text.return_value = ''
    getattr(c, handler)()
    assert getattr(c, attrs) == {} and c.saved == [save] * 3
    assert _data(c) == [
        ('object_attribute_changed', {'obj': 2, 'field': field, 'old': None, 'new': 'abc'}),
        ('object_attribute_changed', {'obj': 2, 'field': field, 'old': 'abc', 'new': None})]


def test_size_logs_stored_dn_prefix():
    c = _Fake()
    c.object_sizes = {2: 'DN10'}
    c.gui.object_size_edit.text.return_value = '50'
    c.on_size_changed()
    assert c.object_sizes == {2: 'DN50'}
    assert _data(c) == [('object_attribute_changed',
                         {'obj': 2, 'field': 'size', 'old': 'DN10', 'new': 'DN50'})]


@pytest.mark.parametrize('handler,attrs,field', [
    ('on_reference_changed', 'object_references', 'reference'),
    ('on_inverted_changed', 'object_inverted', 'inverted'),
])
def test_checkbox_attribute_changes(handler, attrs, field):
    c = _Fake()
    getattr(c, handler)(2)
    getattr(c, handler)(2)
    getattr(c, handler)(0)
    assert getattr(c, attrs) == {2: False}
    assert _data(c) == [
        ('object_attribute_changed', {'obj': 2, 'field': field, 'old': None, 'new': True}),
        ('object_attribute_changed', {'obj': 2, 'field': field, 'old': True, 'new': False})]


def test_attribute_inactive_bus_emits_nothing_and_behaves_the_same():
    c = _Fake(active=False)
    c.gui.object_size_edit.text.return_value = '7'
    c.on_size_changed()
    c.on_reference_changed(2)
    assert c.object_sizes == {2: 'DN7'} and c.object_references == {2: True}
    assert c.events == []


def test_layer_imported_only_when_layer_changed():
    c = _Fake()
    c.gui.open_file.return_value = '/x/l.png'
    c._try_load_layer = lambda f: None  # not found: overlay_layer unchanged
    c.on_import_layer()

    def load(f):
        c.overlay_layer = object()
    c._try_load_layer = load
    c.on_import_layer()
    assert _data(c) == [('layer_imported', {'file': '/x/l.png'})]


class _Mask:
    """``mask == obj`` yields that object's area; records in-place clears."""

    def __init__(self, areas):
        self.areas = dict(areas)

    def __eq__(self, obj):
        return ('eq', obj)

    def __setitem__(self, key, value):
        self.areas.pop(key[1], None)

    def fill(self, value):
        self.areas = {}


class _ClearFake(_Fake):
    _METHODS = _Fake._METHODS + ('on_reset_mask', 'on_reset_object', '_clear_before',
                                 '_curr_object_snapshot', 'on_apply_exclusion_polygon')

    def __init__(self, active=True):
        super().__init__(active)
        self.curr_mask = _Mask({1: 10, 2: 5})
        self.curr_prob = None
        self.object_clicks = {1: {5: {'pos': [[0, 0]], 'neg': []}}, 3: {4: {'pos': [], 'neg': []}}}
        self.calls = []

    def save_current_mask(self):
        self.calls.append(('save', dict(self.curr_mask.areas)))

    def reset_this_interaction(self, cause='other'):
        self.calls.append(('reset', cause))

    def show_current_frame(self):
        self.calls.append(('show',))


@pytest.fixture
def _fake_numpy(monkeypatch):
    mc = _mc_module()
    holder = {}

    def count_nonzero(cmp):
        return holder['mask'].areas.get(cmp[1], 0)
    monkeypatch.setattr(mc, 'np', SimpleNamespace(count_nonzero=count_nonzero))
    monkeypatch.setattr(mc, 'measure', SimpleNamespace(areas=lambda m: dict(m.areas)))
    return holder


def test_reset_mask_logs_areas_and_clicks_before_clear(_fake_numpy):
    c = _ClearFake()
    c.on_reset_mask()
    assert c.calls == [('save', {}), ('reset', 'reset_mask'), ('show',)]
    assert _data(c) == [('frame_cleared', {'frame': 5, 'px_by_obj': {1: 10, 2: 5},
                                           'clicks_by_obj': {1: {'pos': 1, 'neg': 0}}})]


def test_reset_object_logs_removed_px(_fake_numpy):
    c = _ClearFake()
    _fake_numpy['mask'] = c.curr_mask
    c.on_reset_object()
    assert c.curr_mask.areas == {1: 10}
    assert c.calls == [('save', {1: 10}), ('reset', 'reset_object'), ('show',)]
    assert _data(c) == [('object_frame_cleared', {'obj': 2, 'frame': 5, 'px_removed': 5})]


def test_reset_inactive_bus_emits_nothing(_fake_numpy):
    c = _ClearFake(active=False)
    c.on_reset_mask()
    assert c.events == [] and c.curr_mask.areas == {}


def test_exclusion_polygon_rejected_logs_ok_false():
    c = _ClearFake()
    c.negative_anchors = {2: [(5, 1, 1), (5, 2, 2), (4, 3, 3)]}
    c.on_apply_exclusion_polygon()
    c.gui.text.assert_called_once_with("Exclusion polygon requires at least 3 vertices.")
    assert _data(c) == [('exclusion_polygon_applied',
                         {'obj': 2, 'frame': 5, 'n_vertices': 2, 'ok': False, **NO_DIFF})]


class _ImportMask:
    def __init__(self, tag, h=4, w=5):
        self.tag, self.shape = tag, (h, w)

    def max(self):
        return 2


@pytest.mark.parametrize('active', [True, False])
def test_import_mask_logs_objects_before(monkeypatch, active):
    mc = _mc_module()
    areas = {'old': {1: 3, 2: 4}, 'new': {2: 5}}
    seen = []

    def fake_areas(mask):
        seen.append(mask.tag)
        return areas[mask.tag]
    monkeypatch.setattr(mc.measure, 'areas', fake_areas)
    c = _Fake(active=active)
    c.h, c.w, c.num_objects = 4, 5, 3
    c.curr_mask = _ImportMask('old')
    new = _ImportMask('new')
    c.gui.open_file.return_value = 'm.png'
    c.res_man = MagicMock()
    c.res_man.import_mask.return_value = new
    c.show_current_frame = lambda *a, **k: None
    c.save_current_mask = lambda: c.saved.append(('mask', c.curr_mask.tag))
    c.on_import_mask()
    assert c.curr_mask is new and c.saved == [('mask', 'new')]
    if not active:
        assert c.events == [] and seen == []
        return
    assert _data(c) == [('mask_imported', {'file': 'm.png', 'frames': [5], 'objs': [2],
                                           'objs_before': [1, 2]})]
