"""GUI client for the SAM click server (servers/sam_server).

Same surface as ClickController (interact / undo / unanchor / describe), plus
predict_bbox for YOLO boxes and reset_context. Notes:

  * the frame is uploaded once per interaction as lossless PNG; clicks send only JSON;
  * every request carries the full prompt (box + all clicks), so undo is exact and the
    server keeps no hidden per-user state;
  * a YOLO box stays a prompt for every later click on the same object and frame;
  * failures raise SamServerError instead of silently returning None.

Clicks on an object that already has a mask edit that mask. SAM gets it as a prompt, but may
still redraw far from the click, so only the change under the click is applied: a positive
click never removes pixels and a negative one never adds any (see apply_edit).
"""
import base64
import io
from typing import List, Optional, Sequence

import cv2
import numpy as np
import requests
import torch
from PIL import Image

from .event_log.models import ModelDescriptor, describe_sam

UPLOAD_TIMEOUT_S = 120  # first upload also pays model warm-up
PREDICT_TIMEOUT_S = 30


class SamServerError(RuntimeError):
    pass


def sam_request(http: requests.Session, method: str, url: str, ok=(200,),
                **kwargs) -> requests.Response:
    """Every failure, including a status not in ``ok``, is a SamServerError."""
    try:
        r = http.request(method, url, **kwargs)
    except requests.RequestException as exc:
        raise SamServerError(f'SAM server unreachable at {url}: {exc}') from exc
    if r.status_code not in ok:
        raise SamServerError(f'SAM server error {r.status_code} at {url}: {r.text[:300]}')
    return r


def _to_rgb_uint8(image) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return np.ascontiguousarray(image.astype(np.uint8))
    if image.dim() == 4:
        image = image.squeeze(0)
    arr = (image.detach().float().clamp(0, 1) * 255).round().byte()
    return np.ascontiguousarray(arr.permute(1, 2, 0).cpu().numpy())


def apply_edit(current: torch.Tensor, proposed: torch.Tensor, x: float, y: float,
               is_positive: bool) -> torch.Tensor:
    """``current`` plus (or minus) the connected region under the click where they differ."""
    cur, new = current > 0.5, proposed > 0.5
    change = (new & ~cur) if is_positive else (cur & ~new)
    _, regions = cv2.connectedComponents(change.numpy().astype(np.uint8))
    region = regions[int(y), int(x)]
    if region == 0:  # no change of the asked kind under the click
        return current
    where = torch.from_numpy(regions == region)
    return torch.where(where, proposed.to(current.dtype), current)


class SAMClickController:
    def __init__(self, api_url: str = 'http://127.0.0.1:7263', device='cuda'):
        self.api_url = api_url.rstrip('/')
        self.device = device
        self.http = requests.Session()
        self._info: Optional[dict] = None
        self.image_id: Optional[str] = None
        self.clicks: List[List[float]] = []
        self.box: Optional[List[float]] = None
        self.box_image_id: Optional[str] = None
        self._rgb: Optional[np.ndarray] = None
        self._prior_png: Optional[str] = None  # the mask being edited, as sent to the server
        self._edits: List[torch.Tensor] = []  # that mask, then the result of each click (CPU)

    # --- server ---------------------------------------------------------------------
    def server_info(self, refresh: bool = False) -> dict:
        if self._info is None or refresh:
            self._info = sam_request(self.http, 'GET', f'{self.api_url}/info', timeout=5).json()
        return self._info

    def describe(self) -> ModelDescriptor:
        return describe_sam(self.server_info(), 'clicker', self.api_url, prev_mask='edited')

    def _upload(self, rgb: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format='PNG', compress_level=1)
        return sam_request(self.http, 'POST', f'{self.api_url}/images', timeout=UPLOAD_TIMEOUT_S,
                           files={'file': ('frame.png', buf.getvalue(), 'image/png')}
                           ).json()['image_id']

    def _predict(self, rgb: np.ndarray, clicks: Sequence, box) -> torch.Tensor:
        # a box already gives SAM the object; the edit below keeps the mask either way
        prior = self._prior_png if box is None and clicks else None

        def post(ok):
            return sam_request(self.http, 'POST', f'{self.api_url}/predict', ok=ok,
                               json={'image_id': self.image_id, 'clicks': list(clicks),
                                     'box': box, 'prior_png': prior},
                               timeout=PREDICT_TIMEOUT_S)
        r = post(ok=(200, 404))
        if r.status_code == 404:  # evicted from the server LRU
            self.image_id = self._upload(rgb)
            r = post(ok=(200,))
        png = base64.b64decode(r.json()['mask_png'])
        prob = np.asarray(Image.open(io.BytesIO(png)), dtype=np.float32) / 255.0
        return torch.from_numpy(prob).to(self.device)

    # --- ClickController surface ----------------------------------------------------
    def unanchor(self):
        """Start a new interaction: forget clicks and the uploaded frame (keep the box)."""
        self.clicks = []
        self.image_id = None
        self._rgb = None
        self._prior_png, self._edits = None, []

    def reset_context(self):
        """Object changed: also forget the YOLO box."""
        self.unanchor()
        self.box = None
        self.box_image_id = None

    def _active_box(self):
        return self.box if self.box is not None and self.box_image_id == self.image_id else None

    def _set_prior(self, prev_mask: torch.Tensor):
        mask = prev_mask.detach().float().reshape(prev_mask.shape[-2:]).cpu()
        self._prior_png, self._edits = None, []
        if (mask > 0.5).any():
            buf = io.BytesIO()
            Image.fromarray((mask > 0.5).numpy().astype(np.uint8) * 255).save(buf, 'PNG')
            self._prior_png = base64.b64encode(buf.getvalue()).decode('ascii')
            self._edits = [mask]

    def interact(self, image: torch.Tensor, x: int, y: int, is_positive: bool,
                 prev_mask: torch.Tensor = None) -> torch.Tensor:
        if self.image_id is None:
            self._rgb = _to_rgb_uint8(image)
            self.image_id = self._upload(self._rgb)
        if prev_mask is not None:  # first click of an interaction
            self._set_prior(prev_mask)
        self.clicks.append([float(x), float(y), 1 if is_positive else 0])
        try:
            prob = self._predict(self._rgb, self.clicks, self._active_box())
        except SamServerError:
            self.clicks.pop()
            raise
        if self._edits:
            edited = apply_edit(self._edits[-1], prob.cpu(), x, y, is_positive)
            self._edits.append(edited)
            prob = edited.to(self.device)
        return prob

    def undo(self):
        if not self.clicks:
            return None
        self.clicks.pop()
        if self._edits:
            self._edits.pop()
            return self._edits[-1].to(self.device) if self.clicks else None
        if not self.clicks and self._active_box() is None:
            return None
        return self._predict(self._rgb, self.clicks, self._active_box())

    def predict_bbox(self, image_np: np.ndarray, bbox, frame_idx: int = -1,
                     obj_id: int = -1) -> Optional[torch.Tensor]:
        """Mask from a YOLO box; the box then anchors later clicks on this object/frame.

        Returns None on failure (the YOLO callers skip that detection).
        """
        self.unanchor()
        self._rgb = _to_rgb_uint8(image_np)
        try:
            self.image_id = self._upload(self._rgb)
            self.box = [float(v) for v in bbox]
            self.box_image_id = self.image_id
            return self._predict(self._rgb, [], self.box)
        except SamServerError as exc:
            print(f'SAM box prediction failed: {exc}')
            self.reset_context()
            return None
