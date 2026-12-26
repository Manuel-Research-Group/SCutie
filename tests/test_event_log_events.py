import pytest

from gui.event_log.events import (AutoNegativeAnchors, BboxDrawn, Click, ClickIgnored,
                                  ClickSessionEnd, ClickSessionStart)


def _click(**kw):
    base = dict(obj=3, frame=120, x=412.5, y=233.0, positive=True, session_click_idx=0,
                kind='first_annotation', latency_ms=12.5, area_before=0, area_after_model=50,
                area_after_barrier=48, suppressed_other_px=2, via='direct')
    base.update(kw)
    return Click(**base)


def test_click_name_source_and_data():
    e = _click()
    assert e.NAME == 'click' and e.source == 'user'
    assert e.data() == {
        'obj': 3, 'frame': 120, 'x': 412.5, 'y': 233.0, 'positive': True,
        'session_click_idx': 0, 'kind': 'first_annotation', 'latency_ms': 12.5,
        'area_before': 0, 'area_after_model': 50, 'area_after_barrier': 48,
        'suppressed_other_px': 2, 'via': 'direct'}


def test_click_optional_measures_may_be_none():
    d = _click(suppressed_other_px=None, area_after_model=None, via='bbox_center').data()
    assert d['suppressed_other_px'] is None and d['area_after_model'] is None
    assert d['via'] == 'bbox_center'


def test_click_requires_keywords():
    with pytest.raises(TypeError):
        Click(3, 120)


def test_click_session_events():
    s = ClickSessionStart(obj=2, frame=7)
    assert s.NAME == 'click_session_start' and s.source == 'user'
    assert s.data() == {'obj': 2, 'frame': 7}
    e = ClickSessionEnd(obj=2, frame=7, cause='frame_change', n_clicks=3)
    assert e.NAME == 'click_session_end' and e.source == 'user'
    assert e.data() == {'obj': 2, 'frame': 7, 'cause': 'frame_change', 'n_clicks': 3}


def test_click_ignored():
    e = ClickIgnored(reason='out_of_bounds', x=-3.0, y=10.0)
    assert e.NAME == 'click_ignored' and e.source == 'user'
    assert e.data() == {'reason': 'out_of_bounds', 'x': -3.0, 'y': 10.0}


def test_bbox_drawn():
    e = BboxDrawn(x1=1.0, y1=2.0, x2=30.0, y2=40.0, discarded=False)
    assert e.NAME == 'bbox_drawn' and e.source == 'user'
    assert e.data() == {'x1': 1.0, 'y1': 2.0, 'x2': 30.0, 'y2': 40.0, 'discarded': False}


def test_auto_negative_anchors_is_auto():
    e = AutoNegativeAnchors(obj=4, frame=9, count=5)
    assert e.NAME == 'auto_negative_anchors' and e.source == 'auto'
    assert e.data() == {'obj': 4, 'frame': 9, 'count': 5}
