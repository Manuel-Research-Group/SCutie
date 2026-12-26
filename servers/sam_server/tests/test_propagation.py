"""gui/sam_propagator.py against a real server with the fake tracker."""
import numpy as np
import pytest
import requests
import torch

from gui.sam_click_controller import SamServerError
from gui.sam_propagator import SamPropagator

from test_client_server import H, W, server  # noqa: F401 - fixture (rootdir-less import)


class Ctx:
    frame, n_frames, direction, num_objects = 5, 20, 'forward', 3

    def __call__(self):
        return self.frame, self.n_frames, self.direction, self.num_objects


@pytest.fixture
def prop(server):  # noqa: F811
    ctx = Ctx()
    info = requests.get(server[1] + '/info').json()
    assert info['propagation'] is True
    return SamPropagator(server[1], info, ctx, device='cpu'), ctx


def _mask():
    m = torch.zeros((H, W), dtype=torch.long)
    m[10:20, 10:20], m[30:40, 5:9] = 1, 3
    return m


IMG = torch.zeros(3, H, W)


def test_reference_then_propagate(prop):
    p, ctx = prop
    out = p.step(IMG, _mask(), objects=[1, 2, 3], idx_mask=True, force_permanent=True)
    assert out.shape == (4, H, W) and torch.equal(out.argmax(0), _mask())
    for ctx.frame in (6, 7):
        out = p.step(IMG)
    assert torch.equal(out.argmax(0), torch.roll(_mask(), 2, 1))
    assert torch.equal(out.sum(0), torch.ones(H, W))


def test_channel_mask_and_nearest_reference(prop):
    p, ctx = prop
    p.step(IMG, _mask())
    ctx.frame = 9
    channels = torch.stack([(_mask() == i).float() for i in (3, 2, 1)])  # ids 1 and 3 swapped
    p.step(IMG, channels, idx_mask=False, force_permanent=True)
    ctx.frame, ctx.direction = 8, 'backward'
    assert p.step(IMG).argmax(0)[15, 12] == 3
    assert sorted(p.references) == [5, 9]


def test_memory_and_errors(prop):
    p, ctx = prop
    with pytest.raises(SamServerError, match='nothing to propagate'):
        p.step(IMG)
    p.step(IMG, _mask())
    ctx.frame = 6
    p.step(IMG)
    p.end_run()
    assert requests.post(p.api_url + '/propagation/step', data=b'x').status_code == 400
    p.step(IMG)  # a new run starts from the kept reference
    p.clear_memory()
    with pytest.raises(SamServerError):
        p.step(IMG)
    ctx.frame = 5
    p.step(IMG, _mask())
    p.step(IMG, torch.zeros((H, W), dtype=torch.long))  # emptied frame: reference removed
    assert not p.references


def test_descriptor(prop):
    d = prop[0].describe()
    assert d.role == 'propagator' and d.impl == 'sam-server/fake'
