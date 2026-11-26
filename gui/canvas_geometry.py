"""Qt-free geometry for what the canvas draws over the image."""

Point = tuple[int, int]


def fit_ratio(img_w: int, img_h: int, canvas_w: int, canvas_h: int) -> float:
    """Image→screen scale; same as GUI.image_pos_to_pixel_pos."""
    return min(canvas_w / img_w, canvas_h / img_h)


def brush_screen_radius(brush_size: int, ratio: float) -> float:
    # brush_size is already a radius in image pixels (cv2.circle(..., radius=brush_size)).
    return brush_size * ratio


def click_markers(object_clicks: dict, obj_id: int, frame_idx: int,
                  reset_frames=frozenset(),
                  has_mask: bool = True) -> tuple[list[Point], list[Point]]:
    """`reset_frames` holds (obj, frame) pairs whose mask was cleared. As a set, those frames show
    no markers; as a dict {(obj, frame): (n_pos, n_neg)}, only clicks recorded after the reset
    show (the controller keeps the old clicks in object_clicks). `has_mask=False` (the object has
    no pixels in this frame — wiped in an earlier session, or removed) hides every marker."""
    entry = object_clicks.get(obj_id, {}).get(frame_idx)
    key = (obj_id, frame_idx)
    if (not has_mask or entry is None
            or (key in reset_frames and not isinstance(reset_frames, dict))):
        return [], []
    skip_pos, skip_neg = reset_frames.get(key, (0, 0)) if isinstance(reset_frames, dict) else (0, 0)
    return ([tuple(p) for p in entry.get("pos", [])[skip_pos:]],
            [tuple(p) for p in entry.get("neg", [])[skip_neg:]])
