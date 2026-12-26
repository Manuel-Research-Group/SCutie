"""Which masks reach SAM 3 and how its answers are merged (the network itself is a stub)."""
from contextlib import nullcontext
from unittest.mock import MagicMock

import numpy as np
import torch

from servers.sam_server.backends.sam3_tracker import Sam3Tracker

RGB = np.zeros((4, 8, 3), np.uint8)


def _own_column(obj):
    m = torch.full((4, 8), -1.0)
    m[:, obj % 8] = 1
    return m


def _tracker(references, reverse=False, logits=_own_column, **kwargs):
    backend = MagicMock(_torch=torch, device='cpu')
    backend.inference = nullcontext
    backend.processor.transform = lambda t: t
    model = backend.model.inst_interactive_predictor.model

    def init_state(**_):
        return {'prompts': {}, 'output_dict': {'non_cond_frame_outputs': {}},
                'output_dict_per_obj': {}}

    def add_new_mask(state, frame, obj, mask):
        state['prompts'][frame, obj] = int(mask.sum())

    def propagate_in_video(state, start_frame_idx, **_):
        objs = list(dict.fromkeys(obj for _, obj in state['prompts']))
        yield start_frame_idx, objs, None, torch.stack([logits(o)[None] for o in objs]), None

    model.init_state.side_effect = init_state
    model.add_new_mask.side_effect = add_new_mask
    model.propagate_in_video.side_effect = propagate_in_video
    model.max_obj_ptrs_in_encoder = 16
    tracker = Sam3Tracker(backend, **kwargs)
    tracker.start({f: (RGB, m) for f, m in references.items()}, 100, reverse)
    assert model.forward_image.call_count == len(references)  # one image pass per reference
    return tracker


def _mask(*objects):
    m = np.zeros((4, 8), np.uint8)
    for i, obj in enumerate(objects):
        m[:, i] = obj
    return m


def _seen(tracker, frame):
    return set(np.unique(tracker.step(frame, RGB)).tolist()) - {0}


def test_object_missing_from_a_reference_is_unknown_there_not_absent():
    # object 59 was annotated on frame 0 after frame 30 had become a reference
    tracker = _tracker({0: _mask(1, 2, 59), 30: _mask(1, 2)})
    assert [s['prompts'] for s in tracker.states] == [
        {(0, 1): 4, (0, 2): 4, (30, 1): 4, (30, 2): 4}, {(0, 59): 4}]


def test_objects_with_the_same_references_share_batches():
    tracker = _tracker({0: _mask(1, 2, 3)}, objects_per_batch=2)
    assert [s['prompts'] for s in tracker.states] == [{(0, 1): 4, (0, 2): 4}, {(0, 3): 4}]


def test_strongest_object_wins_across_states():
    strength = {1: 1.0, 2: 2.0, 3: 3.0}

    def logits(obj):  # object i covers columns 0..i*2, stronger ones win only where present
        m = torch.full((4, 8), -1.0)
        m[:, 8 - 2 * obj:] = 4 - strength[obj]
        return m
    tracker = _tracker({0: _mask(1, 2, 3), 9: _mask(1, 3)}, logits=logits)
    assert len(tracker.states) == 2
    assert tracker.step(1, RGB)[0].tolist() == [0, 0, 3, 3, 2, 2, 1, 1]


def test_object_erased_from_the_start_frame_does_not_come_back():
    tracker = _tracker({0: _mask(1, 59), 40: _mask(1)})  # 59 erased on 40, run starts there
    assert _seen(tracker, 41) == {1} and _seen(tracker, 42) == {1}


def test_object_missing_from_the_start_frame_enters_at_its_reference():
    masks = _mask(1), _mask(1, 2)
    forward = _tracker({0: masks[0], 3: masks[1]})
    assert [_seen(forward, f) for f in (1, 2, 3, 4)] == [{1}, {1}, {1, 2}, {1, 2}]
    backward = _tracker({9: masks[0], 6: masks[1]}, reverse=True)
    assert [_seen(backward, f) for f in (8, 7, 6, 5)] == [{1}, {1}, {1, 2}, {1, 2}]


def test_empty_start_frame_uses_the_other_references():
    tracker = _tracker({0: _mask(1)})  # frame 9 has no mask, so it is not a reference
    assert _seen(tracker, 10) == {1}
