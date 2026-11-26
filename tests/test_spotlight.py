"""Spotlight rendering, run in a subprocess because conftest.py mocks numpy/cv2."""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")

SCRIPT = r"""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from gui.spotlight import spotlight

img = np.full((40, 40, 3), 200, np.uint8)
mask = np.zeros((40, 40), np.int64)
mask[5:15, 5:15] = 1
mask[20:30, 5:15] = 2
mask[5:15, 20:30] = 3
pal = np.array([[i, 0, 255 - i] for i in range(256)], np.uint8)

def px(out, r, c):
    return [int(v) for v in out[r, c]]

out = spotlight(img, mask, 1, [2, "pipe", 99], pal)
hov = spotlight(img, mask, 1, [2, "pipe", 99], pal, hover=3)
print(json.dumps({
    "shape": list(out.shape), "dtype": str(out.dtype),
    "bg": px(out, 35, 35), "in3": px(out, 10, 25), "edge3": px(out, 5, 25),
    "edge1": px(out, 5, 5), "in1": px(out, 10, 10), "in2": px(out, 25, 10), "hover_edge3": px(hov, 5, 25),
}))
"""


def _run():
    result = subprocess.run([sys.executable, "-c", SCRIPT, ROOT], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_spotlight_pixels():
    r = _run()
    assert r["shape"] == [40, 40, 3] and r["dtype"] == "uint8"
    assert r["bg"] == [int(200 * 0.45)] * 3
    assert r["in3"] == [int(200 * 0.6)] * 3
    assert r["edge3"] == [200] * 3
    assert r["edge1"] == [255] * 3
    # object 1 is 10 px wide, so its 6 px border covers it entirely
    assert r["in1"] == [255] * 3
    # neighbor interior = image*0.45 + palette[2]*0.55, palette[2] = (2, 0, 253)
    assert r["in2"] == [int(200 * 0.45 + 2 * 0.55), int(200 * 0.45), int(200 * 0.45 + 253 * 0.55)]


def test_hover_gets_white_border():
    assert _run()["hover_edge3"] == [255] * 3
