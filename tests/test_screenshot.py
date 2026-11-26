from gui.screenshot import screenshot_paths


def test_paths_are_named_by_frame_object_and_mode(tmp_path):
    paths = screenshot_paths(tmp_path, frame=631, obj=22, mode="annotation")
    assert [p.name for p in paths.values()] == [
        "f0631_obj22_annotation_canvas.png",
        "f0631_obj22_annotation_inspector.png",
        "f0631_obj22_annotation_window.png",
    ]
    assert list(paths) == ["canvas", "inspector", "window"]
    assert all(p.parent == tmp_path for p in paths.values())


def test_existing_shots_are_not_overwritten(tmp_path):
    (tmp_path / "f0007_obj3_connection_canvas.png").write_bytes(b"x")
    paths = screenshot_paths(tmp_path, frame=7, obj=3, mode="connection")
    assert paths["canvas"].name == "f0007_obj3_connection_2_canvas.png"
    assert paths["window"].name == "f0007_obj3_connection_2_window.png"


def test_marker_scale_keeps_on_screen_size_relative_to_image():
    from gui.screenshot import native_marker_scale
    # on screen the image is shown at 0.25x, so a 20 px disc covers 80 image px
    assert native_marker_scale(0.25) == 4
    # never shrink markers below their on-screen size
    assert native_marker_scale(2.0) == 1
