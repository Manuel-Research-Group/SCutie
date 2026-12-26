"""SAM 2.1 click backend (official facebookresearch/sam2 SAM2ImagePredictor).

Kept as the reference the SAM 3 numbers are compared against. Configs are resolved by
the package's own Hydra config search path, e.g. 'configs/sam2.1/sam2.1_hiera_l.yaml'.
"""
import os

import numpy as np

from .base import BackendInfo, Prediction, TorchBackend
from .weights import file_fingerprint

CONFIG_FOR = {
    'sam2.1_hiera_tiny.pt': 'configs/sam2.1/sam2.1_hiera_t.yaml',
    'sam2.1_hiera_small.pt': 'configs/sam2.1/sam2.1_hiera_s.yaml',
    'sam2.1_hiera_base_plus.pt': 'configs/sam2.1/sam2.1_hiera_b+.yaml',
    'sam2.1_hiera_large.pt': 'configs/sam2.1/sam2.1_hiera_l.yaml',
}


class Sam2Backend(TorchBackend):
    def __init__(self, checkpoint: str, config: str = None, device: str = 'cuda'):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self._torch = torch
        config = config or CONFIG_FOR.get(os.path.basename(checkpoint))
        if config is None:
            raise ValueError(f'no known config for {checkpoint}; pass --sam2-config')
        self.predictor = SAM2ImagePredictor(build_sam2(config, checkpoint, device=device))
        self.device = device
        sha, size = file_fingerprint(checkpoint)
        name = os.path.splitext(os.path.basename(checkpoint))[0]
        self.info = BackendInfo(name=name, impl='sam2', weights_path=checkpoint,
                                weights_sha256=sha, weights_bytes=size,
                                config={'config': config, 'dtype': 'bfloat16'}, device=device)

    def set_image(self, rgb: np.ndarray):
        with self.inference():
            self.predictor.set_image(rgb)
        p = self.predictor
        return {'features': p._features, 'orig_hw': p._orig_hw}

    def predict(self, state, points, labels, box, mask_input, multimask) -> Prediction:
        p = self.predictor
        p._features, p._orig_hw, p._is_image_set = state['features'], state['orig_hw'], True
        with self.inference():
            masks, scores, low_res = p.predict(
                point_coords=points, point_labels=labels, box=box, mask_input=mask_input,
                multimask_output=multimask, return_logits=True)
        return Prediction(masks.astype(np.float32), scores.astype(np.float32),
                          low_res.astype(np.float32))
