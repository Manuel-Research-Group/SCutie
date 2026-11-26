"""Spotlight rendering for Connections mode: dim the scene, highlight the active object and its peers."""
import cv2
import numpy as np

_KERNEL = np.ones((3, 3), np.uint8)
_LEVELS = np.arange(256, dtype=np.float64)[:, None]


def _lut(keep: float, tint=(0.0, 0.0, 0.0)) -> np.ndarray:
    """1x256x3 cv2 table of int(level * keep + tint) — same truncation as the float formula."""
    return (_LEVELS * keep + np.asarray(tint, np.float64)).astype(np.uint8).reshape(1, 256, 3)


def _rings(mask16: np.ndarray, widths: list[int]) -> dict[int, np.ndarray]:
    """For each width: uint8 mask of pixels with a different label within `width` px (every object's
    inner border). Dilate/erode grow incrementally so each extra width costs only the extra passes."""
    rings, near_max, near_min, done = {}, mask16, mask16, 0
    for w in sorted(widths):
        near_max = cv2.dilate(near_max, _KERNEL, iterations=w - done)
        near_min = cv2.erode(near_min, _KERNEL, iterations=w - done)
        done = w
        rings[w] = cv2.bitwise_or(cv2.compare(near_max, mask16, cv2.CMP_NE),
                                  cv2.compare(near_min, mask16, cv2.CMP_NE))
    return rings


def _paint_object(out, image, obj8, keep, tint, ring, edge_color):
    """Re-tint one object and colour its border, working only inside its bounding box."""
    x, y, w, h = cv2.boundingRect(obj8)
    roi = (slice(y, y + h), slice(x, x + w))
    m = obj8[roi]
    cv2.copyTo(cv2.LUT(image[roi], _lut(keep, tint)), m, out[roi])
    edge = cv2.bitwise_and(m, ring[roi])
    out[roi][edge > 0] = edge_color


def spotlight(image: np.ndarray, mask: np.ndarray, selected: int, neighbors: list,
              palette: np.ndarray, hover: int | None = None) -> np.ndarray:
    pal = np.asarray(palette, np.float64)
    color = lambda obj_id: pal[obj_id % len(pal)]
    mask16 = np.ascontiguousarray(mask, np.uint16)
    counts = np.bincount(mask16.ravel())
    present = lambda obj_id: 0 < obj_id < len(counts) and counts[obj_id] > 0

    peers = [n for n in neighbors if isinstance(n, int) and n != selected and present(n)]
    has_sel = present(selected)
    show_hover = (hover is not None and present(hover)
                  and hover != selected and hover not in peers)
    rings = _rings(mask16, [3] + ([4] if peers or show_hover else []) + ([6] if has_sel else []))

    # Every object dimmed to 0.6 with a grey 3 px border; background dimmed to 0.45.
    image = np.ascontiguousarray(image)
    out = cv2.LUT(image, _lut(0.6))
    out[rings[3] > 0] = 200
    bg8 = cv2.compare(mask16, 0, cv2.CMP_EQ)
    cv2.copyTo(cv2.LUT(image, _lut(0.45)), bg8, out)

    obj8 = lambda obj_id: cv2.compare(mask16, obj_id, cv2.CMP_EQ)
    for p in peers:
        _paint_object(out, image, obj8(p), 0.45, color(p) * 0.55, rings[4],
                      np.clip(color(p) * 1.8, 0, 255).astype(np.uint8))
    if has_sel:
        _paint_object(out, image, obj8(selected), 0.4, color(selected) * 0.6, rings[6], 255)
    if show_hover:
        hover8 = obj8(hover)
        out[cv2.bitwise_and(hover8, rings[4]) > 0] = 255
    return out
