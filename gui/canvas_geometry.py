"""Qt-free geometry for what the canvas draws over the image."""

Point = tuple[int, int]


def fit_ratio(img_w: int, img_h: int, canvas_w: int, canvas_h: int) -> float:
    """Image→screen scale; same as GUI.image_pos_to_pixel_pos."""
    return min(canvas_w / img_w, canvas_h / img_h)


def brush_screen_radius(brush_size: int, ratio: float) -> float:
    # brush_size is already a radius in image pixels (cv2.circle(..., radius=brush_size)).
    return brush_size * ratio


def click_markers(object_clicks: dict, obj_id: int, frame_idx: int,
                  reset_frames=frozenset()) -> tuple[list[Point], list[Point]]:
    if (obj_id, frame_idx) in reset_frames:
        return [], []
    entry = object_clicks.get(obj_id, {}).get(frame_idx)
    if entry is None:
        return [], []
    return ([tuple(p) for p in entry.get("pos", [])],
            [tuple(p) for p in entry.get("neg", [])])
