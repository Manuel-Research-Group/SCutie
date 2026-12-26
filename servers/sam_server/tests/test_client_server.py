"""End-to-end: real uvicorn server (fake backend) <-> gui/sam_click_controller.py."""
import socket
import threading
import time

import numpy as np
import pytest
import torch
import uvicorn

from gui.sam_click_controller import SAMClickController, SamServerError
from servers.sam_server.app import create_app
from servers.sam_server.backends.fake import FakeBackend

H, W = 48, 64


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


@pytest.fixture(scope='module')
def server():
    backend = FakeBackend()
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(backend, cache_images=1), host='127.0.0.1',
                                        port=port, log_level='warning'))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield backend, f'http://127.0.0.1:{port}'
    srv.should_exit = True
    th.join(5)


def _image(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (1, 3, H, W), generator=g).float() / 255


def test_clicks_undo_and_descriptor(server):
    _, url = server
    ctrl = SAMClickController(url, device='cpu')
    img = _image()
    m1 = ctrl.interact(img, 20, 20, True)
    assert m1.shape == (H, W) and m1.dtype == torch.float32
    assert m1[20, 20] > 0.99 and m1[40, 60] < 0.01
    m2 = ctrl.interact(img, 50, 30, True)
    assert m2[30, 50] > 0.99 and m2[20, 20] > 0.99
    m3 = ctrl.interact(img, 20, 20, False)
    assert m3[20, 20] < 0.01
    back = ctrl.undo()
    assert torch.equal(back, m2)
    d = ctrl.describe()
    assert d.role == 'clicker' and d.name == 'fake' and d.impl == 'sam-server/fake'


def test_box_anchors_later_clicks_until_object_changes(server):
    _, url = server
    ctrl = SAMClickController(url, device='cpu')
    img = _image(1)
    rgb = (img[0].permute(1, 2, 0) * 255).round().byte().numpy()
    boxed = ctrl.predict_bbox(rgb, [10, 10, 30, 30])
    assert boxed[20, 20] > 0.99 and boxed[5, 5] < 0.01
    ctrl.unanchor()  # GUI starts a click interaction on the same object
    m = ctrl.interact(img, 28, 28, True)
    assert m[31, 31] < 0.01  # disk clipped by the kept box
    ctrl.reset_context()  # object changed: box forgotten
    m = ctrl.interact(img, 28, 28, True)
    assert m[31, 31] > 0.99


def test_evicted_image_is_reuploaded(server):
    _, url = server
    a, b = SAMClickController(url, device='cpu'), SAMClickController(url, device='cpu')
    a.interact(_image(2), 10, 10, True)
    b.interact(_image(3), 10, 10, True)  # cache_images=1 evicts a's frame
    m = a.interact(_image(2), 30, 30, True)
    assert m[10, 10] > 0.99 and m[30, 30] > 0.99


def test_bad_click_raises_and_is_not_kept(server):
    _, url = server
    ctrl = SAMClickController(url, device='cpu')
    img = _image(4)
    ctrl.interact(img, 10, 10, True)
    with pytest.raises(SamServerError):
        ctrl.interact(img, W + 5, 10, True)
    assert len(ctrl.clicks) == 1


def test_unreachable_server_is_reported():
    ctrl = SAMClickController(f'http://127.0.0.1:{_free_port()}', device='cpu')
    with pytest.raises(SamServerError, match='unreachable'):
        ctrl.server_info()
    assert ctrl.predict_bbox(np.zeros((H, W, 3), np.uint8), [1, 1, 5, 5]) is None


def _existing():
    m = torch.zeros(H, W)
    m[5:25, 5:25] = 1
    return m


def test_clicks_edit_the_existing_mask_instead_of_replacing_it(server):
    backend, url = server
    ctrl = SAMClickController(url, device='cpu')
    img, base = _image(6), _existing()
    backend.calls.clear()
    m1 = ctrl.interact(img, 28, 15, True, prev_mask=base[None, None])
    assert backend.calls == [{'n_points': 1, 'box': False, 'mask_input': True,
                              'multimask': False}]
    assert (m1[base > 0.5] > 0.5).all()  # nothing the user had is lost
    assert m1[15, 30] > 0.5  # and the clicked piece is added
    m2 = ctrl.interact(img, 8, 8, False)
    assert m2[8, 8] < 0.5 and m2[15, 30] > 0.5
    assert not ((m2 > 0.5) & ~(m1 > 0.5)).any()  # a negative click never adds
    assert torch.equal(ctrl.undo(), m1)
    assert ctrl.undo() is None


def test_new_interaction_starts_from_its_own_mask(server):
    _, url = server
    ctrl = SAMClickController(url, device='cpu')
    img = _image(7)
    ctrl.interact(img, 28, 15, True, prev_mask=_existing())
    ctrl.unanchor()
    m = ctrl.interact(img, 50, 35, True, prev_mask=torch.zeros(H, W))
    assert m[35, 50] > 0.5 and m[10, 10] < 0.5


def test_box_mask_is_kept_when_clicking_after_a_box(server):
    _, url = server
    ctrl = SAMClickController(url, device='cpu')
    img = _image(8)
    boxed = ctrl.predict_bbox((img[0].permute(1, 2, 0) * 255).round().byte().numpy(),
                              [10, 10, 30, 30])
    ctrl.unanchor()
    m = ctrl.interact(img, 12, 12, True, prev_mask=boxed)
    assert (m[boxed > 0.5] > 0.5).all()
