"""SAM 3 click backend ("SAM 1 task": points / box / mask_input on one image).

Uses the official facebookresearch/sam3 package with enable_inst_interactivity=True,
exactly as examples/sam3_for_sam1_task_example.ipynb. The image goes through the SAM 3
backbone at its native 1008x1008 input; masks come back at the original resolution.

Only the sam3.pt checkpoint (HF facebook/sam3) carries the image model; SAM 3.1
(facebook/sam3.1) ships a video multiplex checkpoint only, so it is not a click backend.
"""
from typing import Optional

import numpy as np

from .base import BackendInfo, Prediction, TorchBackend
from .weights import file_fingerprint


class Sam3Backend(TorchBackend):
    can_propagate = True
    low_res_size = 288

    def __init__(self, checkpoint: Optional[str] = None, device: str = 'cuda'):
        import torch
        from PIL import Image
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import download_ckpt_from_hf

        self._torch = torch
        self._Image = Image
        if checkpoint is None:
            checkpoint = download_ckpt_from_hf(version='sam3')
        if device.startswith('cuda') and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False,
                                            enable_inst_interactivity=True, device='cpu')
        # Clicks, boxes and tracking use neither the text encoder (1.3 GiB) nor the open-vocabulary
        # detector (0.1 GiB). Built on the CPU and dropped here, they never take GPU memory.
        self.model.backbone.language_backbone = None
        for part in ('transformer', 'geometry_encoder', 'segmentation_head', 'dot_prod_scoring'):
            assert hasattr(self.model, part), part
            setattr(self.model, part, None)
        self.model.to(device)
        self.processor = Sam3Processor(self.model, device=device)
        self.device = device
        sha, size = file_fingerprint(checkpoint)
        self.info = BackendInfo(name='sam3', impl='sam3', weights_path=checkpoint,
                                weights_sha256=sha, weights_bytes=size,
                                config={'resolution': self.processor.resolution,
                                        'dtype': 'bfloat16', 'task': 'sam1_inst_interactive'},
                                device=device)

    def tracker(self):
        from .sam3_tracker import Sam3Tracker
        return Sam3Tracker(self)

    def set_image(self, rgb: np.ndarray):
        with self.inference():
            state = self.processor.set_image(self._Image.fromarray(rgb))
        # the rest are detector features, about 110 MiB per cached image
        state['backbone_out'] = {'sam2_backbone_out': state['backbone_out']['sam2_backbone_out']}
        return state

    def predict(self, state, points, labels, box, mask_input, multimask) -> Prediction:
        with self.inference():
            masks, scores, low_res = self.model.predict_inst(
                state, point_coords=points, point_labels=labels, box=box,
                mask_input=mask_input, multimask_output=multimask, return_logits=True)
        return Prediction(masks.astype(np.float32), scores.astype(np.float32),
                          low_res.astype(np.float32))
