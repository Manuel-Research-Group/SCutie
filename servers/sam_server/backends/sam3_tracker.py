"""SAM 3 mask propagation (the "SAM 2 task"), fed one frame at a time.

Uses the tracker that ships in sam3.pt, as examples/sam3_for_sam2_video_task_example.ipynb,
but with add_new_mask prompts and without loading the video: the caller streams the frames.
It shares every weight with the click model, so it costs no extra memory while idle.

Reference masks become SAM "conditioning frames": they never expire, and the 4 closest in
time to each frame are attended to. An object missing from a reference is unknown there, not
absent: it may have been annotated later. An empty mask would make SAM drop it near that frame.
SAM shares conditioning frames within a state, so objects are grouped by their references.
The frame a run starts from is the exception: what is missing there was not asked for, so it
stays out until the run reaches a reference that has it.
"""
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


class Sam3Tracker:
    def __init__(self, backend, objects_per_batch: int = 16):
        self.torch = backend._torch
        self.backend = backend
        self.model = backend.model.inst_interactive_predictor.model
        # Same network as the official video model, which only differs in these two switches.
        # Clicks on single images use neither.
        self.model.backbone = backend.model.backbone
        self.model.use_memory_selection = True
        self.objects_per_batch = objects_per_batch
        self.states: List[dict] = []
        self.frames: List[Tuple[int, ...]] = []  # reference frames of each state
        self.start_frame: Optional[int] = None  # known at the first step

    def _features(self, rgb: np.ndarray):
        t = self.torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        image = self.backend.processor.transform(t.to(self.backend.device)).unsqueeze(0)
        return image, self.model.forward_image(image)

    def _set_frame(self, frame: int, rgb: np.ndarray):
        feats = self._features(rgb)
        for s in self.states:
            s['cached_features'] = {frame: feats}

    def start(self, references: Dict[int, Tuple[np.ndarray, np.ndarray]], num_frames: int,
              reverse: bool = False):
        """references: {frame: (rgb HxWx3 uint8, label map HxW)}; 0 is background."""
        self.stop()
        frames_of: Dict[int, List[int]] = defaultdict(list)
        for frame in sorted(references):
            for obj in np.unique(references[frame][1]).tolist():
                if obj:
                    frames_of[obj].append(frame)
        if not frames_of:
            raise ValueError('the reference masks contain no object')
        self.reverse, self.num_frames = bool(reverse), int(num_frames)
        self.h, self.w = next(iter(references.values()))[1].shape
        n = self.objects_per_batch
        sharing: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
        for obj in sorted(frames_of):
            sharing[tuple(frames_of[obj])].append(obj)
        batches = [(frames, objs[i:i + n]) for frames, objs in sharing.items()
                   for i in range(0, len(objs), n)]
        self.frames = [frames for frames, _ in batches]
        with self.backend.inference():
            self.states = [self.model.init_state(video_height=self.h, video_width=self.w,
                                                 num_frames=self.num_frames)
                           for _ in batches]
            for frame, (rgb, mask) in sorted(references.items()):
                self._set_frame(frame, rgb)
                labels = self.torch.from_numpy(mask.astype(np.int64)).to(self.backend.device)
                for state, (frames, group) in zip(self.states, batches):
                    if frame not in frames:
                        continue
                    for obj in group:
                        self.model.add_new_mask(state, frame, obj, labels == obj)
                    # encode this frame now, while its image features are the cached ones
                    self.model.propagate_in_video_preflight(state)

    def _entered(self, frames: Tuple[int, ...], frame: int) -> bool:
        """Whether objects with these reference frames take part in the run at ``frame``."""
        if not any(self.start_frame in f for f in self.frames):
            return True  # started from an empty frame: every reference counts
        first, last = sorted((self.start_frame, frame))
        return any(first <= f <= last for f in frames)

    def step(self, frame: int, rgb: np.ndarray) -> np.ndarray:
        """Label map (uint8 HxW) of one frame. Call with consecutive frames."""
        if not self.states:
            raise RuntimeError('no active propagation')
        if self.start_frame is None:
            self.start_frame = frame + 1 if self.reverse else frame - 1
        torch = self.torch
        with self.backend.inference():
            self._set_frame(frame, rgb)
            best = torch.zeros((self.h, self.w), device=self.backend.device)
            label = torch.zeros((self.h, self.w), dtype=torch.uint8, device=self.backend.device)
            for state, frames in zip(self.states, self.frames):
                if not self._entered(frames, frame):
                    continue
                for _, obj_ids, _, logits, _ in self.model.propagate_in_video(
                        state, start_frame_idx=frame, max_frame_num_to_track=0,
                        reverse=self.reverse, tqdm_disable=True):
                    top, idx = logits[:, 0].float().max(0)
                    win = top > best  # best starts at 0, SAM's mask threshold
                    ids = torch.tensor(obj_ids, dtype=torch.uint8, device=label.device)
                    label[win] = ids[idx[win]]
                    best = torch.maximum(best, top)
                self._trim(state)
            return label.cpu().numpy()

    def _trim(self, state: dict):
        """Drop the memories frame_filter can never pick again (result is unchanged)."""
        store = state['output_dict']['non_cond_frame_outputs']
        newest = sorted(store, reverse=not self.reverse)
        good = [f for f in newest if store[f]['eff_iou_score'] > self.model.mf_threshold]
        keep = set(newest[:1]) | set(good[:self.model.max_obj_ptrs_in_encoder])
        for d in [state['output_dict'], *state['output_dict_per_obj'].values()]:
            for f in [f for f in d['non_cond_frame_outputs'] if f not in keep]:
                del d['non_cond_frame_outputs'][f]

    def stop(self):
        self.states, self.frames, self.start_frame = [], [], None
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
