"""Pure numpy measurements over uint8 HxW label masks.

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
    counts = _counts(mask.ravel())
    counts.pop(0, None)
    return counts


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
    """{obj: {area_before, area_after, iou}}; before=None -> no baseline.

    Single pass: one joint (before, after) histogram gives areas and
    intersections for every id at once. Pixels that are background in both
    masks are left out: they never count towards an id > 0.
    """
    if before is None:
        after_areas = np.bincount(after.ravel(), minlength=256)
        return {int(o): {'area_before': None,
                         'area_after': int(after_areas[int(o)]), 'iou': None}
                for o in objs}
    b, a = before.ravel(), after.ravel()
    fg = (b != 0) | (a != 0)
    joint = (b[fg].astype(np.uint16) << 8) | a[fg].astype(np.uint16)
    h = np.bincount(joint, minlength=65536).reshape(256, 256)
    area_b = h.sum(axis=1)
    area_a = h.sum(axis=0)
    out = {}
    for o in objs:
        o = int(o)
        inter = int(h[o, o])
        ab, aa = int(area_b[o]), int(area_a[o])
        union = ab + aa - inter
        out[o] = {'area_before': ab, 'area_after': aa,
                  'iou': inter / union if union else None}
    return out


def suppressed_other_px(obj_prob, prev_prob, tar_obj: int) -> int:
    """Pixels the raw clicker output gave ``tar_obj`` (> 0.5) that another object already owned.

    Mirrors the protection rule in ``ClickInteraction.predict``: ``prev_prob`` is the K+1 channel
    prob map the interaction started from. Works on numpy arrays and torch tensors alike; inputs
    are not modified.
    """
    if prev_prob.shape[0] <= 2:
        return 0  # only background and the target: no other object to protect
    others = prev_prob[1:] > 0.5
    others[int(tar_obj) - 1] = False
    others = others.any(0)
    return int(((obj_prob.reshape(others.shape) > 0.5) & others).sum())
