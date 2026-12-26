from tests._real_python import run_real

PRE = '''
import json
import numpy as np
from gui.event_log import measure
def m(rows):
    return np.array(rows, dtype=np.uint8)
'''


def test_areas():
    out = run_real(PRE + '''
a = measure.areas(m([[0,1,1,0],[2,2,2,0],[0,0,0,0],[0,0,0,3]]))
assert all(type(k) is int and type(v) is int for k, v in a.items())
print(json.dumps(a))
''')
    assert out == {'1': 2, '2': 3, '3': 1}


def test_edit_diff_brush_takes_bg_and_other_object():
    out = run_real(PRE + '''
before = m([[0,0,1,1],[0,0,1,1],[0,0,0,0],[0,0,0,0]])
keep = before.copy()
after = before.copy()
after[0,0] = 2; after[0,1] = 2; after[0,2] = 2
d = measure.edit_diff(before, after, 2)
assert np.array_equal(before, keep)
print(json.dumps(d))
''')
    assert out['added_from_bg'] == 2
    assert out['taken_from'] == {'1': 1}
    assert out['removed'] == 0
    assert out['lost_to'] == {}
    assert (out['area_before'], out['area_after']) == (0, 3)
    assert out['bbox'] == [0, 0, 2, 0]


def test_edit_diff_eraser_and_lost_to():
    out = run_real(PRE + '''
before = m([[2,2,2,2],[0,0,0,0],[0,0,0,0],[0,0,0,0]])
after = before.copy()
after[0,0] = 0; after[0,1] = 0; after[0,2] = 0; after[0,3] = 5
print(json.dumps(measure.edit_diff(before, after, 2)))
''')
    assert out['removed'] == 3
    assert out['lost_to'] == {'5': 1}
    assert out['area_before'] == 4 and out['area_after'] == 0
    assert out['bbox'] == [0, 0, 3, 0]


def test_edit_diff_no_change():
    out = run_real(PRE + '''
a = m([[0,1],[1,0]])
print(json.dumps(measure.edit_diff(a, a.copy(), 1)))
''')
    assert out['bbox'] is None and out['removed'] == 0


def test_iou():
    out = run_real(PRE + '''
a = m([[1,1],[0,0]]); b = m([[0,0],[1,1]]); z = m([[0,0],[0,0]])
print(json.dumps([measure.iou(a, a), measure.iou(a, b), measure.iou(z, z),
                  measure.iou(a, m([[1,0],[0,0]]))]))
''')
    assert out == [1.0, 0.0, None, 0.5]


def test_object_changes():
    out = run_real(PRE + '''
before = m([[1,1],[2,0]]); after = m([[1,0],[2,2]])
r = measure.object_changes(before, after, [1, 2, 3])
r0 = measure.object_changes(None, after, [1])
print(json.dumps([r, r0]))
''')
    r, r0 = out
    assert r['1'] == {'area_before': 2, 'area_after': 1, 'iou': 0.5}
    assert r['2'] == {'area_before': 1, 'area_after': 2, 'iou': 0.5}
    assert r['3'] == {'area_before': 0, 'area_after': 0, 'iou': None}
    assert r0['1'] == {'area_before': None, 'area_after': 1, 'iou': None}


def test_object_changes_matches_reference_and_is_pure():
    out = run_real(PRE + '''
rng = np.random.default_rng(0)
before = rng.integers(0, 5, (40, 50)).astype(np.uint8)
after = rng.integers(0, 5, (40, 50)).astype(np.uint8)
b0, a0 = before.copy(), after.copy()
objs = [1, 2, 3, 4, 7]
got = measure.object_changes(before, after, objs)
ref = {}
for o in objs:
    x, y = before == o, after == o
    u = int((x | y).sum())
    ref[o] = {'area_before': int(x.sum()), 'area_after': int(y.sum()),
              'iou': (int((x & y).sum()) / u) if u else None}
assert got == ref, (got, ref)
assert np.array_equal(before, b0) and np.array_equal(after, a0)
assert all(type(v['area_before']) is int for v in got.values())
print(json.dumps(got))
''')
    assert out['7'] == {'area_before': 0, 'area_after': 0, 'iou': None}
    assert out['1']['area_before'] > 0


SUPPRESSED = '''
import json
import numpy as np
from gui.event_log import measure
# prev: bg + 3 objects, 2x3 image; obj 1 at (0,0); obj 2 at (0,1),(0,2); obj 3 at (1,2)
prev = np.zeros((4, 2, 3), dtype=np.float32)
prev[1, 0, 0] = 1; prev[2, 0, 1] = 1; prev[2, 0, 2] = 1; prev[3, 1, 2] = 1
prev[0] = 1 - prev[1:].sum(0)
raw = np.array([[0.9, 0.9, 0.2], [0.8, 0.6, 0.7]], dtype=np.float32)  # model output for obj 2
keep = (prev.copy(), raw.copy())
out = [measure.suppressed_other_px(raw, prev, 2), measure.suppressed_other_px(raw[None], prev, 1)]
assert np.array_equal(prev, keep[0]) and np.array_equal(raw, keep[1])
try:
    import torch
    t = [measure.suppressed_other_px(torch.from_numpy(raw), torch.from_numpy(prev), 2),
         measure.suppressed_other_px(torch.from_numpy(raw)[None], torch.from_numpy(prev), 1)]
except ImportError:
    t = out
assert all(type(v) is int for v in out + t)
print(json.dumps({'np': out, 'torch': t}))
'''


def test_suppressed_other_px_numpy_and_torch():
    out = run_real(SUPPRESSED)
    # target 2: raw>0.5 at (0,0),(0,1),(1,0),(1,1),(1,2); others (1, 3) own (0,0),(1,2) -> 2
    # target 1: others (2, 3) own (0,1),(0,2),(1,2); raw>0.5 there at (0,1),(1,2) -> 2
    assert out['np'] == [2, 2]
    assert out['torch'] == out['np']
