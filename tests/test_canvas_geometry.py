from gui.canvas_geometry import brush_screen_radius, click_markers, fit_ratio

CLICKS = {1: {81: {"pos": [[10, 20]], "neg": [[5, 5]], "dims": [100, 100]}}}


def test_fit_ratio_landscape_and_portrait():
    assert fit_ratio(1920, 1080, 960, 1080) == 0.5
    assert fit_ratio(1080, 1920, 1000, 1000) == 1000 / 1920


def test_brush_screen_radius_scales_image_radius():
    assert brush_screen_radius(24, 0.5) == 12


def test_click_markers_returns_pos_and_neg_tuples():
    assert click_markers(CLICKS, 1, 81) == ([(10, 20)], [(5, 5)])


def test_click_markers_missing_frame_or_object():
    assert click_markers(CLICKS, 1, 82) == ([], [])
    assert click_markers(CLICKS, 2, 81) == ([], [])


def test_click_markers_ignores_reset_frames():
    assert click_markers(CLICKS, 1, 81, {(1, 81)}) == ([], [])
