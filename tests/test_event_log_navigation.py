"""Navigation, playback, settings, exports, deprecated features and session-end flushes (audit)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gui.event_log.brush_size import BrushSizeLog
from gui.event_log.bus import EventBus
from gui.event_log.events import (DeprecatedFeatureUsed, Export, FrameChanged, ObjectRemoved,
                                  Playback, Screenshot, SettingsChanged, Undo, VisChanged)
from gui.event_log.listeners.provenance import ProvenanceTracker
from gui.event_log.stroke import StrokeAccumulator


def _mc_module():
    import gui.main_controller as mc  # lazy: tests/ritm/conftest.py un-mocks torch/numpy
    return mc


# ------------------------------------------------------------------ event data()
def test_navigation_events_data():
    e = FrameChanged(from_frame=3, to_frame=4, left_dirty=True, origin='arrow')
    assert e.NAME == 'frame_changed' and e.source == 'user'
    assert e.data() == {'from_frame': 3, 'to_frame': 4, 'left_dirty': True, 'origin': 'arrow'}
    e = Playback(state='start')
    assert e.NAME == 'playback' and e.data() == {'state': 'start'}


def test_settings_export_screenshot_data():
    e = VisChanged(field='vis_mode', old='davis', new='fade')
    assert e.NAME == 'vis_changed'
    assert e.data() == {'field': 'vis_mode', 'old': 'davis', 'new': 'fade'}
    e = SettingsChanged(field='scale_factor', old=None, new=2.5)
    assert e.NAME == 'settings_changed'
    assert e.data() == {'field': 'scale_factor', 'old': None, 'new': 2.5}
    e = Export(kind='binary_masks', path='/w/binary_masks', params={'target_objects': [1]})
    assert e.NAME == 'export'
    assert e.data() == {'kind': 'binary_masks', 'path': '/w/binary_masks',
                        'params': {'target_objects': [1]}}
    e = Screenshot(paths={'canvas': '/w/s/a_canvas.png'}, frame=3, obj=2, failed=['window'])
    assert e.NAME == 'screenshot'
    assert e.data() == {'paths': {'canvas': '/w/s/a_canvas.png'}, 'frame': 3, 'obj': 2,
                        'failed': ['window']}


def test_deprecated_feature_data_and_provenance():
    e = DeprecatedFeatureUsed(feature='yolo', action='auto_add', frame=4, obj=3, source='auto')
    assert e.NAME == 'deprecated_feature_used' and e.source == 'auto'
    assert e.data() == {'feature': 'yolo', 'action': 'auto_add', 'frame': 4, 'obj': 3}
    p = ProvenanceTracker(None)
    p({'event': e.NAME, 'data': e.data()})
    p({'event': e.NAME, 'data': DeprecatedFeatureUsed(
        feature='cotracker', action='track', frame=None, obj=None).data()})
    assert p.state(4, 3)['source'] == 'deprecated'
    assert len(p._entries) == 1


def test_object_removed_failed_defaults_and_provenance():
    e = ObjectRemoved(obj=4, frames=[1], px_by_frame={1: 7}, clicks_snapshot=None,
                      cancelled_at=None, undo_backup_discarded=None)
    assert e.data()['failed'] is False
    p = ProvenanceTracker(None)
    p._set(1, 4, 'click')
    p._set(2, 4, 'click')
    failed = ObjectRemoved(obj=4, frames=[1], px_by_frame={1: 7}, clicks_snapshot=None,
                           cancelled_at=None, undo_backup_discarded=None, failed=True)
    p({'event': 'object_removed', 'data': failed.data()})
    assert p.state(1, 4)['source'] == 'cleared'  # written without the object before the error
    assert p.state(2, 4)['source'] == 'click'  # never reached
    assert Undo(result='failed', obj=4, n_frames=1, seconds_since_remove=None).data()[
        'n_frames'] == 1


# ------------------------------------------------------------------ fake controller
class _Slider:
    """Qt semantics: valueChanged (-> on_slider_update) fires only when the value changes."""

    def __init__(self, ctrl, value):
        self.ctrl, self.v = ctrl, value

    def value(self):
        return self.v

    def setValue(self, v):
        if v != self.v:
            self.v = v
            self.ctrl.on_slider_update()


class _Fake:
    _METHODS = ('_log', '_log_capture', '_emit', 'on_slider_update', 'on_next_frame',
                'on_prev_frame', 'on_jump_to_frame', 'on_play_video_timer', '_frame_changed', '_checkpoint_provenance',
                '_close_brush_stroke', '_end_click_session', 'on_app_closing', 'hit_number_key',
                'set_vis_mode', 'on_configure_scale', 'on_fps_dial_change',
                'on_bitrate_dial_change', 'on_set_save_visualization_mode',
                'on_save_soft_mask_toggle', 'compute_point_tracks', 'on_remove_object_all_frames',
                '_removal_before', '_object_removed', '_undo_logged', 'on_undo_delete',
                '_set_frame_via', '_setting_changed', '_deprecated', '_flush_brush_size')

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
        self._recorder = SimpleNamespace(close=lambda: None)
        self._event_stroke = None
        self._event_click_session = None
        self._event_frame_origin = None
        self._event_frame_from = None
        self._event_removed_at = None
        self.curr_object, self.curr_ti = 2, 5
        self.length = self.T = 10
        self.curr_frame_dirty = False
        self.propagating = False
        self.gui = MagicMock()
        self.gui.tl_slider = _Slider(self, 5)
        self.click_ctrl = MagicMock()
        self.calls = []

    def save_current_mask(self):
        self.calls.append(('save', self.curr_ti))

    def load_current_image_mask(self):
        self.calls.append(('load', self.curr_ti))

    def reset_this_interaction(self, cause='other'):
        self.calls.append(('reset', cause))
        self._log(lambda: self._end_click_session(cause))

    def show_current_frame(self, *a, **k):
        pass

    def _refresh_possible_connections_ui(self, obj):
        pass


def _data(c, name=None):
    return [(e['event'], e['data']) for e in c.events if name is None or e['event'] == name]


def test_two_next_frames_log_arrow_origin():
    c = _Fake()
    c.on_next_frame()
    c.curr_frame_dirty = True
    c.on_next_frame()
    assert _data(c) == [
        ('frame_changed', {'from_frame': 5, 'to_frame': 6, 'left_dirty': False, 'origin': 'arrow'}),
        ('frame_changed', {'from_frame': 6, 'to_frame': 7, 'left_dirty': True, 'origin': 'arrow'})]
    assert c._event_frame_origin is None and c.curr_ti == 7 and c.errors == []


def test_frame_change_origins_slider_jump_playback():
    c = _Fake()
    c.gui.tl_slider.setValue(8)  # user dragged the slider
    c.gui.lcd.text.return_value = '2 / 9'
    c.on_jump_to_frame()
    c.on_prev_frame(10)  # clamped to 0
    c.on_play_video_timer()
    c.curr_ti = 9
    c.gui.tl_slider.v = 9
    c.on_play_video_timer()  # wraps to 0: from is the frame before the timer moved curr_ti
    got = [(d['from_frame'], d['to_frame'], d['origin']) for _, d in _data(c)]
    assert got == [(5, 8, 'slider'), (8, 2, 'jump'), (2, 0, 'arrow'), (0, 1, 'playback'),
                   (9, 0, 'playback')]
    assert c._event_frame_origin is None and c._event_frame_from is None


def test_frame_change_not_logged_when_unchanged_or_propagating():
    c = _Fake()
    c.on_slider_update()  # refresh at the end of a propagation: same frame
    c.propagating = True
    c.on_next_frame()  # propagate_fn during a run
    assert c.events == [] and c.curr_ti == 6


def test_frame_change_inactive_behaves_the_same():
    c = _Fake(active=False)
    c.on_next_frame()
    assert c.events == [] and c.curr_ti == 6
    assert c.calls == [('reset', 'frame_change'), ('load', 6)]


def test_stroke_closed_before_frame_changed(monkeypatch):
    c = _Fake()
    _open_stroke(c, monkeypatch)
    c.on_next_frame()
    assert [e['event'] for e in c.events] == ['brush_stroke', 'frame_changed']
    assert c.events[0]['data']['closed_by'] == 'frame_change'


def _open_stroke(c, monkeypatch):
    from gui.event_log import measure
    monkeypatch.setattr(measure, 'edit_diff', lambda b, a, o: {
        'area_before': 0, 'area_after': 3, 'added_from_bg': 3, 'removed': 0,
        'taken_from': {}, 'lost_to': {}, 'bbox': [0, 0, 1, 1]})
    c.curr_mask = object()
    c._event_stroke = StrokeAccumulator(obj=2, frame=5, tool='brush', effective_erase=False,
                                        radius=4, mask_before=object(), t0=0.0)
    c._event_stroke.add(1, 1)


class _Timer:
    def start(self):
        pass

    def stop(self):
        pass


def test_session_end_flushes_pending_state_first(monkeypatch):
    c = _Fake()
    c.gui._event_brush_size = BrushSizeLog(c._emit, _Timer())
    c.gui._event_brush_size.dial_changed(10, 14)
    _open_stroke(c, monkeypatch)
    c._event_click_session = {'obj': 2, 'frame': 5, 'n_clicks': 3}
    c.on_app_closing('window_close')
    c.on_app_closing('about_to_quit')  # second trigger: no-op
    assert [e['event'] for e in c.events] == [
        'brush_size_changed', 'brush_stroke', 'click_session_end', 'session_end']
    assert c.events[1]['data']['closed_by'] == 'session_end'
    assert c.events[2]['data'] == {'obj': 2, 'frame': 5, 'cause': 'app_closing', 'n_clicks': 3}
    assert c.events[3]['data'] == {'reason': 'window_close'}
    assert c._event_stroke is None and c._event_click_session is None and c.errors == []


def test_session_end_flush_steps_are_independent():
    c = _Fake()
    c.gui._event_brush_size = SimpleNamespace(flush=MagicMock(side_effect=RuntimeError('x')))
    c._event_click_session = {'obj': 2, 'frame': 5, 'n_clicks': 1}
    c.on_app_closing('window_close')
    assert [e['event'] for e in c.events] == ['click_session_end', 'session_end']


def test_object_switch_mid_stroke_closes_it_first(monkeypatch):
    c = _Fake()
    for attr in ('object_labels', 'object_models', 'object_sizes', 'object_references',
                 'object_inverted'):
        setattr(c, attr, {})
    _open_stroke(c, monkeypatch)
    c.hit_number_key(2)  # same object: nothing
    assert c._event_stroke is not None
    c.hit_number_key(3, origin='key')
    assert [e['event'] for e in c.events] == ['brush_stroke', 'object_selected']
    d = c.events[0]['data']
    assert d['closed_by'] == 'object_change' and d['obj'] == 2
    assert c._event_stroke is None and c.curr_object == 3


def test_vis_and_settings_changed_only_on_change():
    c = _Fake()
    c.vis_mode = 'davis'
    c.gui.combo.currentText.return_value = 'fade'
    c.set_vis_mode()
    c.set_vis_mode()
    c.scale_factor = None

    def save_cfg(v):
        c.scale_factor = v
    c.save_workspace_config = save_cfg
    c.gui.open_scale_dialog.return_value = 2.5
    c.on_configure_scale()
    c.on_configure_scale()
    c.output_fps = 30
    c.gui.fps_dial.value.return_value = 24
    c.on_fps_dial_change()
    c.output_bitrate = 10
    c.gui.bitrate_dial.value.return_value = 10
    c.on_bitrate_dial_change()
    c.save_visualization_mode = 'None'
    c.gui.save_visualization_combo.currentText.return_value = 'Always'
    c.on_set_save_visualization_mode()
    c.save_soft_mask = False
    c.gui.save_soft_mask_checkbox.isChecked.return_value = True
    c.on_save_soft_mask_toggle()
    assert _data(c) == [
        ('vis_changed', {'field': 'vis_mode', 'old': 'davis', 'new': 'fade'}),
        ('settings_changed', {'field': 'scale_factor', 'old': None, 'new': 2.5}),
        ('settings_changed', {'field': 'output_fps', 'old': 30, 'new': 24}),
        ('settings_changed', {'field': 'save_visualization_mode', 'old': 'None',
                              'new': 'Always'}),
        ('settings_changed', {'field': 'save_soft_mask', 'old': False, 'new': True})]
    assert c.vis_mode == 'fade' and c.scale_factor == 2.5 and c.output_fps == 24


def test_cotracker_logged_only_with_anchors():
    c = _Fake()
    c.negative_anchors = {}
    c.compute_point_tracks()
    c.negative_anchors = {3: []}
    c.length = 0
    c.res_man = MagicMock()
    c.device = 'cpu'
    c.compute_point_tracks()
    c.negative_anchors = {3: [], 4: [(0, 1.0, 2.0)]}
    c.cotracker = MagicMock(return_value=(MagicMock(), MagicMock()))
    c.compute_point_tracks()
    assert _data(c) == [('deprecated_feature_used', {'feature': 'cotracker', 'action': 'track',
                                                     'frame': None, 'obj': None})]
    assert c.events[0]['source'] == 'auto'


# ------------------------------------------------------------------ removal / undo failures
class _RemMask:
    def __eq__(self, obj):
        return ('eq', obj)

    def __setitem__(self, key, value):
        pass


@pytest.fixture
def removal(monkeypatch, tmp_path):
    mc = _mc_module()
    yes, no = 1, 2
    monkeypatch.setattr(mc, 'QMessageBox', SimpleNamespace(
        question=lambda *a: yes, StandardButton=SimpleNamespace(Yes=yes, No=no)))
    monkeypatch.setattr(mc, 'np', SimpleNamespace(any=lambda m: True,
                                                  count_nonzero=lambda m: 7))
    masks = tmp_path / 'masks'
    masks.mkdir()
    for i in range(3):
        (masks / f'{i:05d}.png').write_bytes(b'x')
    c = _Fake()
    c.length = 3
    c.cfg = {'workspace': str(tmp_path)}
    c.last_deleted_info = None
    c.object_clicks, c.object_labels, c.object_models, c.object_sizes = {}, {}, {}, {}
    saved = []

    def save_mask(ti, mask):
        if ti == 1:
            raise OSError('disk full')
        saved.append(ti)
    c.res_man = SimpleNamespace(soft_mask_dir=str(tmp_path / 'soft'), mask_dir=str(masks),
                                names=[f'{i:05d}' for i in range(3)],
                                get_mask=lambda ti: _RemMask(), save_mask=save_mask)
    c.provenance._set(0, 2, 'click')
    c.provenance._set(1, 2, 'click')
    return c, saved


def test_removal_failure_logs_frames_saved_so_far(removal):
    c, saved = removal
    c.on_remove_object_all_frames()
    assert saved == [0] and c.last_deleted_info is None  # behaviour unchanged
    (name, d), = _data(c)
    assert name == 'object_removed'
    assert d['failed'] is True and d['frames'] == [0] and d['px_by_frame'] == {0: 7}
    assert d['cancelled_at'] is None
    assert c.provenance.state(0, 2)['source'] == 'cleared'
    assert c.provenance.state(1, 2)['source'] == 'click'


def test_removal_failure_inactive_emits_nothing(removal):
    c, saved = removal
    c.bus.stop()
    c.on_remove_object_all_frames()
    assert saved == [0] and c.events == []


def test_undo_failure_counts_frames_restored(monkeypatch, tmp_path):
    mc = _mc_module()
    c = _Fake()
    backup = tmp_path / 'b'
    (backup / 'masks').mkdir(parents=True)
    for i in range(3):
        (backup / 'masks' / f'{i:05d}.png').write_bytes(b'x')
    restored = []

    def invalidate(ti):
        if ti == 2:
            raise OSError('boom')
        restored.append(ti)
    c.res_man = SimpleNamespace(names=[f'{i:05d}' for i in range(3)], mask_dir=str(tmp_path),
                                invalidate=invalidate)
    c.last_deleted_info = {'id': 4, 'backup_dir': str(backup), 'has_soft_mask': False,
                           'frames_affected': [0, 2], 'label': ''}
    c.on_undo_delete()
    assert restored == [0]
    assert _data(c) == [('undo', {'result': 'failed', 'obj': 4, 'n_frames': 1,
                                  'seconds_since_remove': None})]


# ------------------------------------------------------------------ YOLO (deprecated)
class _YoloFake(_Fake):
    _METHODS = _Fake._METHODS + ('accept_yolo_candidate', 'on_bbox_complete',
                                 '_yolo_edit_started')

    def __init__(self, active=True):
        super().__init__(active)
        self._event_click_via = 'direct'
        self._event_yolo_edit_pending = False
        self.active_model_name = 'RITM'
        self.object_labels = {}
        self.num_objects = 2
        self.clicks = []
        self.candidates = [{'bbox_xyxy': [0, 0, 10, 20], 'class_name': 'valve'}]

    def get_current_yolo_candidates(self):
        return self.candidates

    def on_add_object(self, *, origin='user'):
        self.num_objects += 1
        self.curr_object = self.num_objects

    def save_labels(self):
        pass

    def remove_yolo_candidate(self, idx):
        self.candidates.pop(idx)

    def click_fn(self, action, x, y):
        self.clicks.append((action, x, y, self._event_click_via))


def test_yolo_accept_logged_before_bbox_and_click_via_yolo():
    c = _YoloFake()
    c.accept_yolo_candidate(0)
    assert [e['event'] for e in c.events] == ['deprecated_feature_used', 'bbox_drawn']
    assert c.events[0]['data'] == {'feature': 'yolo', 'action': 'accept', 'frame': 5, 'obj': 3}
    assert c.clicks == [('left', 5.0, 10.0, 'yolo')]
    assert c._event_click_via == 'direct' and c._event_yolo_edit_pending is False
    assert c.provenance.state(5, 3)['source'] == 'deprecated'
    c.on_bbox_complete(0, 0, 4, 4)  # a later manual box is not YOLO
    assert c.clicks[-1][3] == 'bbox_center'


def test_yolo_edit_marks_next_bbox_click():
    c = _YoloFake()
    c._log(c._yolo_edit_started)
    c.on_bbox_complete(0, 0, 4, 4)
    assert c.events[0]['data'] == {'feature': 'yolo', 'action': 'edit', 'frame': 5, 'obj': 2}
    assert c.clicks == [('left', 2.0, 2.0, 'yolo')]
    assert c._event_yolo_edit_pending is False


def test_yolo_accept_inactive_behaves_the_same():
    c = _YoloFake(active=False)
    c.accept_yolo_candidate(0)
    assert c.events == [] and c.clicks == [('left', 5.0, 10.0, 'yolo')]
    assert c.object_labels == {3: 'valve'} and c.candidates == []


def test_yolo_edit_marker_reset_by_discarded_box():
    c = _YoloFake()
    c._log(c._yolo_edit_started)
    c.on_bbox_complete(0, 0, 1, 1)  # tiny drag: discarded, no click
    assert c.clicks == [] and c._event_yolo_edit_pending is False
    c.on_bbox_complete(0, 0, 4, 4)  # later ordinary box
    assert c.clicks == [('left', 2.0, 2.0, 'bbox_center')]


def test_frame_change_saves_provenance(tmp_path):
    c = _Fake()
    c.provenance.path = str(tmp_path / 'provenance.json')
    c.on_next_frame()
    assert not (tmp_path / 'provenance.json').exists()  # not dirty: nothing written
    c.provenance._set(6, 2, 'click')
    c.on_next_frame()
    assert (tmp_path / 'provenance.json').exists() and c.errors == []


def test_frame_change_inactive_saves_nothing(tmp_path):
    c = _Fake(active=False)
    c.provenance.path = str(tmp_path / 'provenance.json')
    c.provenance._set(6, 2, 'click')
    c.on_next_frame()
    assert not (tmp_path / 'provenance.json').exists()
