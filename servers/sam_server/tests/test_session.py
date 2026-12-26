import numpy as np
import pytest

from servers.sam_server.backends.fake import FakeBackend
from servers.sam_server.session import ImageEntry, ImageStore, image_id_of, run_prompts


@pytest.fixture
def setup():
    backend = FakeBackend()
    rgb = np.zeros((60, 80, 3), dtype=np.uint8)
    return backend, ImageEntry(backend.set_image(rgb), 60, 80)


def test_first_click_is_multimask_then_refines_with_previous_logits(setup):
    backend, entry = setup
    run_prompts(backend, entry, [(20, 20, 1), (50, 30, 1), (22, 20, 0)], None)
    assert [c['multimask'] for c in backend.calls] == [True, False, False]
    assert [c['mask_input'] for c in backend.calls] == [False, True, True]
    assert [c['n_points'] for c in backend.calls] == [1, 2, 3]


def test_box_makes_first_click_single_mask(setup):
    backend, entry = setup
    run_prompts(backend, entry, [(20, 20, 1)], (5, 5, 40, 40))
    assert backend.calls == [{'n_points': 1, 'box': True, 'mask_input': False,
                              'multimask': False}]


def test_prefixes_are_cached_so_new_click_and_undo_are_cheap(setup):
    backend, entry = setup
    clicks = [(20, 20, 1), (50, 30, 1)]
    run_prompts(backend, entry, clicks, None)
    n = len(backend.calls)
    run_prompts(backend, entry, clicks + [(60, 40, 1)], None)
    assert len(backend.calls) == n + 1
    undone = run_prompts(backend, entry, clicks[:1], None)  # undo to first click
    assert len(backend.calls) == n + 1
    assert undone.mask_logits.shape == (1, 60, 80)


def test_box_only_and_empty_prompt(setup):
    backend, entry = setup
    pred = run_prompts(backend, entry, [], (10, 10, 30, 30))
    assert (pred.mask_logits[0] > 0).sum() == 21 * 21
    with pytest.raises(ValueError):
        run_prompts(backend, entry, [], None)


def test_store_is_lru():
    store = ImageStore(capacity=2)
    for k in 'abc':
        store.put(k, ImageEntry(None, 1, 1))
    assert store.ids() == ['b', 'c']
    store.get('b')
    store.put('d', ImageEntry(None, 1, 1))
    assert store.ids() == ['b', 'd']


def test_image_id_depends_on_pixels_and_shape():
    a = np.zeros((2, 3, 3), np.uint8)
    assert image_id_of(a) == image_id_of(a.copy())
    assert image_id_of(a) != image_id_of(np.zeros((3, 2, 3), np.uint8))
    b = a.copy(); b[0, 0, 0] = 1
    assert image_id_of(a) != image_id_of(b)


def test_long_click_sequence_costs_one_step_per_click():
    backend = FakeBackend()
    entry = ImageEntry(backend.set_image(np.zeros((40, 40, 3), np.uint8)), 40, 40)
    clicks = [(i, 5, 1) for i in range(30)]  # more than the prefix cache holds
    for k in range(1, 31):
        run_prompts(backend, entry, clicks[:k], None)
    assert len(backend.calls) == 30
