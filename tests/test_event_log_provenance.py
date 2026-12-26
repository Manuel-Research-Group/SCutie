import json
import os

from gui.event_log.listeners.provenance import ProvenanceTracker


def env(event, **data):
    return {'v': 1, 'seq': 1, 'event': event, 'data': data}


def prop(tr, frame, objs, run_id='r1'):
    tr(env('propagation_frame', run_id=run_id, frame=frame,
           objects={str(o): {'area_before': 0, 'area_after': 5, 'iou': 1.0} for o in objs}))


def test_propagated_then_click_is_correction():
    tr = ProvenanceTracker(None)
    prop(tr, 3, [1])
    assert tr.classify_click(3, 1, True) == 'correction_of_propagated'
    tr(env('click', obj=1, frame=3))
    st = tr.state(3, 1)
    assert st['source'] == 'propagated' and st['run_id'] == 'r1'
    assert st['edited_after_propagation'] is True and st['ops'] == ['click']
    assert tr.is_manually_edited(3, 1)


def test_propagation_ignores_zero_area():
    tr = ProvenanceTracker(None)
    tr(env('propagation_frame', run_id='r', frame=1,
           objects={'1': {'area_before': 0, 'area_after': 0, 'iou': 0.0}}))
    assert tr.state(1, 1) is None


def test_click_without_mask_is_first_annotation():
    tr = ProvenanceTracker(None)
    assert tr.classify_click(0, 1, False) == 'first_annotation'
    tr(env('click', obj=1, frame=0))
    assert tr.state(0, 1)['source'] == 'click'


def test_click_after_click_is_refinement():
    tr = ProvenanceTracker(None)
    tr(env('click', obj=1, frame=0))
    assert tr.classify_click(0, 1, True) == 'refinement'
    tr(env('brush_stroke', obj=2, frame=0, effective_erase=False, taken_from={}))
    assert tr.classify_click(0, 2, True) == 'refinement'
    assert tr.classify_click(0, 9, True) == 'other'


def test_brush_taken_from_and_erase():
    tr = ProvenanceTracker(None)
    prop(tr, 0, [2])
    tr(env('brush_stroke', obj=1, frame=0, effective_erase=False, taken_from={'2': 4}))
    assert tr.state(0, 2)['ops'] == ['taken_by_brush']
    assert tr.state(0, 1)['source'] == 'brush'
    tr(env('brush_stroke', obj=2, frame=0, effective_erase=True, taken_from={}))
    assert tr.state(0, 2)['ops'] == ['taken_by_brush', 'erase']


def test_reprop_resets_edited_flag():
    tr = ProvenanceTracker(None)
    prop(tr, 3, [1])
    tr(env('click', obj=1, frame=3))
    prop(tr, 3, [1], run_id='r2')
    st = tr.state(3, 1)
    assert st['run_id'] == 'r2' and st['edited_after_propagation'] is False and st['ops'] == []
    assert not tr.is_manually_edited(3, 1)


def test_clear_marks_cleared():
    tr = ProvenanceTracker(None)
    prop(tr, 1, [1, 2])
    tr(env('frame_cleared', frame=1, px_by_obj={'1': 10}))
    assert tr.state(1, 1)['source'] == 'cleared'
    assert tr.state(1, 2)['source'] == 'propagated'
    tr(env('object_frame_cleared', obj=2, frame=1))
    assert tr.state(1, 2)['source'] == 'cleared'
    assert tr.classify_click(1, 2, False) == 'first_annotation'
    tr(env('click', obj=2, frame=1))
    assert tr.state(1, 2)['source'] == 'click'


def test_undo_restores_snapshot():
    tr = ProvenanceTracker(None)
    prop(tr, 1, [1])
    tr(env('click', obj=1, frame=2))
    before = tr.state(1, 1)
    tr(env('object_removed', obj=1, frames=[1, 2, 3], cancelled_at=None))
    assert tr.state(1, 1)['source'] == 'cleared'
    assert tr.state(3, 1)['source'] == 'cleared'
    tr(env('undo', result='restored', obj=1))
    assert tr.state(1, 1) == before
    assert tr.state(2, 1)['source'] == 'click'
    assert tr.state(3, 1) is None


def test_removed_cancelled_and_undo_other_results_noop():
    tr = ProvenanceTracker(None)
    prop(tr, 1, [1])
    tr(env('object_removed', obj=1, frames=[1], cancelled_at=1))
    assert tr.state(1, 1)['source'] == 'propagated'
    tr(env('object_removed', obj=1, frames=[1], cancelled_at=None))
    tr(env('undo', result='nothing', obj=1))
    assert tr.state(1, 1)['source'] == 'cleared'


def test_first_seen_marks_preexisting_only_unknown():
    tr = ProvenanceTracker(None)
    prop(tr, 0, [1])
    tr(env('mask_first_seen', frame=0, objs=[1, 2]))
    assert tr.state(0, 1)['source'] == 'propagated'
    assert tr.state(0, 2)['source'] == 'preexisting'
    assert tr.unknown(0, [1, 2, 3]) == [3]


def test_import_and_deprecated():
    tr = ProvenanceTracker(None)
    tr(env('mask_imported', frames=[0, 1], objs=[1]))
    assert tr.state(1, 1)['source'] == 'import'
    tr(env('deprecated_feature_used', frame=1, obj=1))
    assert tr.state(1, 1)['ops'] == ['deprecated']
    tr(env('deprecated_feature_used', frame=None, obj=1))
    tr(env('deprecated_feature_used', frame=5, obj=None))
    assert tr.state(5, 1) is None
    tr(env('polyline_applied', obj=3, frame=0))
    tr(env('exclusion_polygon_applied', obj=3, frame=0))
    assert tr.state(0, 3)['source'] == 'polyline'
    assert tr.state(0, 3)['ops'] == ['exclusion_polygon']


def test_from_events_ignores_truncated_tail():
    lines = [json.dumps(env('click', obj=1, frame=0)) + '\n',
             json.dumps(env('click', obj=1, frame=1))[:-5]]
    tr = ProvenanceTracker.from_events(lines)
    assert tr.state(0, 1) is not None and tr.state(1, 1) is None


def test_save_atomic_and_skipped_when_unchanged(tmp_path):
    p = str(tmp_path / 'provenance.json')
    tr = ProvenanceTracker(p)
    tr.save()
    assert not os.path.exists(p)
    tr(env('click', obj=1, frame=0))
    tr.save()
    data = json.load(open(p))
    assert data['v'] == 1 and data['entries']['0:1']['source'] == 'click'
    assert os.listdir(tmp_path) == ['provenance.json']
    os.utime(p, (1, 1))
    tr.save()
    assert os.stat(p).st_mtime == 1
    tr(env('click', obj=1, frame=1))
    tr.save()
    assert os.stat(p).st_mtime != 1


def test_path_none_never_writes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tr = ProvenanceTracker(None)
    tr(env('click', obj=1, frame=0))
    tr.save()
    assert os.listdir(tmp_path) == []


def test_restart_rebuilds_state_and_saves_full_set(tmp_path):
    p = str(tmp_path / 'provenance.json')
    first = [env('propagation_frame', run_id='r', frame=1, objects={'1': {'area_after': 3}}),
             env('click', obj=2, frame=0),
             env('object_removed', obj=1, frames=[1], cancelled_at=None)]
    lines = [json.dumps(e) + '\n' for e in first]
    tr = ProvenanceTracker.from_events(lines, p)
    assert tr.classify_click(0, 2, True) == 'refinement'
    tr(env('undo', result='restored', obj=1))
    assert tr.state(1, 1)['source'] == 'propagated'
    tr(env('click', obj=3, frame=5))
    tr.save()
    assert set(json.load(open(p))['entries']) == {'1:1', '0:2', '5:3'}


def test_manual_edit_after_other_origin_counts():
    tr = ProvenanceTracker(None)
    tr(env('mask_first_seen', frame=0, objs=[1]))
    assert not tr.is_manually_edited(0, 1)
    tr(env('click', obj=1, frame=0))
    assert tr.is_manually_edited(0, 1)
    tr(env('mask_imported', frames=[1], objs=[1]))
    assert not tr.is_manually_edited(1, 1)
    tr(env('brush_stroke', obj=1, frame=1, effective_erase=False, taken_from={}))
    assert tr.is_manually_edited(1, 1)
    tr(env('mask_first_seen', frame=2, objs=[1]))
    tr(env('deprecated_feature_used', frame=2, obj=1))
    assert not tr.is_manually_edited(2, 1)


def test_from_events_skips_malformed_and_counts():
    good = json.dumps(env('click', obj=1, frame=0))
    lines = ['[1, 2]\n', '{"data": {}}\n', json.dumps(env('propagation_frame', frame=1)) + '\n',
             'not json\n', good + '\n', '\n', '{"event": "click", "data": null}\n']
    tr = ProvenanceTracker.from_events(lines)
    assert tr.skipped_lines == 5
    assert tr.state(0, 1)['source'] == 'click'


def test_propagation_empties_edited_object_clears_it():
    tr = ProvenanceTracker(None)
    tr(env('click', obj=1, frame=10))
    assert tr.is_manually_edited(10, 1)
    tr(env('propagation_frame', run_id='r1', frame=10,
           objects={'1': {'area_before': 5, 'area_after': 0, 'iou': None}}))
    st = tr.state(10, 1)
    assert st == {'source': 'cleared', 'run_id': 'r1', 'model': None,
                  'edited_after_propagation': False, 'ops': []}
    assert not tr.is_manually_edited(10, 1)
    prop(tr, 10, [1], run_id='r2')  # reappears: plain propagated, not a corrected frame
    assert tr.state(10, 1)['source'] == 'propagated' and not tr.is_manually_edited(10, 1)


def test_import_clears_objects_absent_from_imported_mask():
    tr = ProvenanceTracker(None)
    tr(env('click', obj=1, frame=4))
    tr(env('click', obj=2, frame=4))
    tr(env('mask_imported', file='m.png', frames=[4], objs=[2], objs_before=[1, 2]))
    assert tr.state(4, 1)['source'] == 'cleared' and not tr.is_manually_edited(4, 1)
    assert tr.state(4, 2)['source'] == 'import'


def test_import_without_objs_before_is_back_compatible():
    tr = ProvenanceTracker(None)
    tr(env('click', obj=1, frame=4))
    tr(env('mask_imported', file='m.png', frames=[4], objs=[2]))
    assert tr.state(4, 1)['source'] == 'click' and tr.state(4, 2)['source'] == 'import'


def test_from_events_records_first_handler_error():
    good = json.dumps(env('click', obj=1, frame=0))
    bad1 = json.dumps(env('click', frame=0))  # missing obj -> KeyError
    bad2 = json.dumps(env('object_frame_cleared', obj=1))
    tr = ProvenanceTracker.from_events([good, bad1, bad2, '{trunc'])
    assert tr.skipped_lines == 3
    assert tr.first_error == repr(KeyError('obj'))
    assert ProvenanceTracker.from_events([good]).first_error is None


def test_entry_names_the_last_model_that_wrote_the_mask():
    tr = ProvenanceTracker(None)

    def send(event, clicker, propagator, **data):
        tr({'event': event, 'models': {'clicker': clicker, 'propagator': propagator},
            'data': {'frame': 1, 'obj': 2, **data}})

    send('brush_stroke', 'ritm-a', 'cutie-b')
    assert tr.state(1, 2)['model'] is None
    send('click', 'sam3-c', 'cutie-b')
    assert tr.state(1, 2)['model'] == 'sam3-c'
    send('propagation_frame', 'sam3-c', 'sam3-d', run_id='r', objects={'2': {'area_after': 9}})
    assert tr.state(1, 2)['model'] == 'sam3-d'
    send('brush_stroke', 'sam3-c', 'cutie-b')  # a brush edit keeps the model it corrects
    assert tr.state(1, 2)['model'] == 'sam3-d'
