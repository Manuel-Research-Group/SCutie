"""Pure numpy measurements over uint8 HxW label masks (audit only).

All functions return plain Python ints/floats/lists so results are
JSON-serializable. Inputs are never modified. Keep numpy out of
``gui.event_log.__init__``.
"""
import numpy as np


def _counts(values: np.ndarray) -> dict:
    if values.size == 0:
        return {}
    c = np.bincount(values, minlength=1)
    ids = np.flatnonzero(c)
    return {int(i): int(c[i]) for i in ids}


def areas(mask: np.ndarray) -> dict:
    """Pixel count per object id > 0 present in the mask."""
    c = np.bincount(mask.ravel())
    c[0:1] = 0
    return {int(i): int(c[i]) for i in np.flatnonzero(c)}


def edit_diff(before: np.ndarray, after: np.ndarray, obj: int) -> dict:
    was = before == obj
    now = after == obj
    area_before = int(np.count_nonzero(was))
    area_after = int(np.count_nonzero(now))
    gained = now & ~was
    lost = was & ~now
    taken = before[gained]
    lost_after = after[lost]
    changed = before != after
    if changed.any():
        rows = np.flatnonzero(changed.any(axis=1))
        cols = np.flatnonzero(changed.any(axis=0))
        bbox = [int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])]
    else:
        bbox = None
    taken_from = _counts(taken)
    added_from_bg = taken_from.pop(0, 0)
    lost_to = _counts(lost_after)
    removed = lost_to.pop(0, 0)
    return {
        'area_before': area_before,
        'area_after': area_after,
        'added_from_bg': added_from_bg,
        'removed': removed,
        'taken_from': taken_from,
        'lost_to': lost_to,
        'bbox': bbox,
    }


def iou(a: np.ndarray, b: np.ndarray):
    """IoU of two boolean-able masks; None when the union is empty."""
    a = a.astype(bool, copy=False)
    b = b.astype(bool, copy=False)
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return None
    return float(np.count_nonzero(a & b)) / union


def object_changes(before, after: np.ndarray, objs: list) -> dict:
    """{obj: {area_before, area_after, iou}}; before=None -> no baseline."""
    after_areas = areas(after)
    before_areas = areas(before) if before is not None else None
    out = {}
    for o in objs:
        o = int(o)
        if before is None:
            out[o] = {'area_before': None, 'area_after': after_areas.get(o, 0),
                      'iou': None}
        else:
            out[o] = {'area_before': before_areas.get(o, 0),
                      'area_after': after_areas.get(o, 0),
                      'iou': iou(before == o, after == o)}
    return out
