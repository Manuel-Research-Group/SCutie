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


def test_click_markers_hidden_when_object_has_no_mask_in_frame():
    # clicks persist in clicks.json, so after a restart only the wiped mask tells us to hide them
    assert click_markers(CLICKS, 1, 81, has_mask=False) == ([], [])


def test_click_markers_shows_only_clicks_made_after_reset_offset():
    clicks = {1: {81: {"pos": [[10, 20], [30, 40]], "neg": [[5, 5]]}}}
    # reset happened at 1 pos + 1 neg click; one new positive click came after it
    assert click_markers(clicks, 1, 81, {(1, 81): (1, 1)}) == ([(30, 40)], [])
