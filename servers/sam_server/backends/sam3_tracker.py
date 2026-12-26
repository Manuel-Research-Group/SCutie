"""SAM 3 mask propagation (the "SAM 2 task"), fed one frame at a time.

Uses the tracker that ships in sam3.pt, as examples/sam3_for_sam2_video_task_example.ipynb,
but with add_new_mask prompts and without loading the video: the caller streams the frames.
It shares every weight with the click model, so it costs no extra memory while idle.

Reference masks become SAM "conditioning frames": they never expire, and the 4 closest in
time to each frame are attended to. An object absent from a reference counts as not visible
there, the same as in Cutie.
"""
from typing import Dict, List, Tuple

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
        self.objects: List[int] = []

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
        self.objects = sorted({int(o) for _, m in references.values() for o in np.unique(m)} - {0})
        if not self.objects:
            raise ValueError('the reference masks contain no object')
        self.reverse, self.num_frames = bool(reverse), int(num_frames)
        self.h, self.w = next(iter(references.values()))[1].shape
        n = self.objects_per_batch
        self.groups = [self.objects[i:i + n] for i in range(0, len(self.objects), n)]
        with self.backend.inference():
            self.states = [self.model.init_state(video_height=self.h, video_width=self.w,
                                                 num_frames=self.num_frames)
                           for _ in self.groups]
            for frame, (rgb, mask) in sorted(references.items()):
                self._set_frame(frame, rgb)
                labels = self.torch.from_numpy(mask.astype(np.int64)).to(self.backend.device)
                for state, group in zip(self.states, self.groups):
                    for obj in group:  # absent objects get an empty mask: "not visible here"
                        self.model.add_new_mask(state, frame, obj, labels == obj)
                    # encode this frame now, while its image features are the cached ones
                    self.model.propagate_in_video_preflight(state)

    def step(self, frame: int, rgb: np.ndarray) -> np.ndarray:
        """Label map (uint8 HxW) of one frame. Call with consecutive frames."""
        if not self.states:
            raise RuntimeError('no active propagation')
        torch = self.torch
        with self.backend.inference():
            self._set_frame(frame, rgb)
            best = torch.zeros((self.h, self.w), device=self.backend.device)
            label = torch.zeros((self.h, self.w), dtype=torch.uint8, device=self.backend.device)
            for state, group in zip(self.states, self.groups):
                for _, _, _, logits, _ in self.model.propagate_in_video(
                        state, start_frame_idx=frame, max_frame_num_to_track=0,
                        reverse=self.reverse, tqdm_disable=True):
                    top, idx = logits[:, 0].float().max(0)
                    win = top > best  # best starts at 0, SAM's mask threshold
                    ids = torch.tensor(group, dtype=torch.uint8, device=label.device)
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
        self.states, self.objects = [], []
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
