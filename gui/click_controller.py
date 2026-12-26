import torch
from .ritm.controller import InteractiveController
from .ritm.inference import utils
from .event_log.models import ModelDescriptor, describe_ritm


class ClickController:
    def __init__(self, checkpoint_path: str, device: str = 'cuda', max_size: int = 800):
        model = utils.load_is_model(checkpoint_path, device, cpu_dist_maps=True)

        self.checkpoint_path = checkpoint_path  # audit only (event log descriptor)
        self.max_size = max_size
        self.zoomin_params = {
            'skip_clicks': 1,
            'target_size': 480,
            'expansion_ratio': 1.4,
        }
        self.fast_mode = False

        self.controller = InteractiveController(model, device, self._build_predictor_params())
        self.anchored = False
        self.device = device

    def _build_predictor_params(self):
        return {
            'brs_mode': 'NoBRS' if self.fast_mode else 'f-BRS-B',
            'prob_thresh': 0.5,
            'zoom_in_params': self.zoomin_params,
            'predictor_params': {
                'net_clicks_limit': 8,
                'max_size': self.max_size,
            },
            'brs_opt_func_params': {'min_iou_diff': 1e-3},
            'lbfgs_params': {'maxfun': 20},
            'with_flip': not self.fast_mode,
        }

    def set_fast_mode(self, fast: bool):
        if fast == self.fast_mode:
            return
        self.fast_mode = fast
        self.controller.reset_predictor(self._build_predictor_params())

    def describe(self) -> ModelDescriptor:
        """Audit descriptor of the current RITM setup; reads state only."""
        return describe_ritm(self.checkpoint_path, self.fast_mode, self.zoomin_params,
                             self._build_predictor_params()['brs_mode'], str(self.device))

    def unanchor(self):
        self.anchored = False

    def interact(self, image: torch.Tensor, x: int, y: int, is_positive: bool,
                 prev_mask: torch.Tensor):
        if not self.anchored:
            image = image.to(self.device, non_blocking=True)
            self.controller.set_image(image)
            self.controller.reset_predictor()
            self.anchored = True

        self.controller.add_click(x, y, is_positive, prev_mask=prev_mask)
        # return self.controller.result_mask
        return self.controller.probs_history[-1][1]
        # return (self.controller.probs_history[-1][1] > 0.5).float()

    def undo(self):
        self.controller.undo_click()
        if len(self.controller.probs_history) == 0:
            return None
        else:
            return (self.controller.probs_history[-1][1] > 0.5).float()
