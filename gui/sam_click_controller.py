"""GUI client for the SAM click server (servers/sam_server).

Same surface as ClickController (interact / undo / unanchor / describe), plus
predict_bbox for YOLO boxes and reset_context. Notes:

  * the frame is uploaded once per interaction as lossless PNG; clicks send only JSON;
  * every request carries the full prompt (box + all clicks), so undo is exact and the
    server keeps no hidden per-user state;
  * a YOLO box stays a prompt for every later click on the same object and frame;
  * failures raise SamServerError instead of silently returning None.

prev_mask (an existing Cutie/brush mask) is not fed to SAM: SAM's mask_input expects its
own low-res logits, and a foreign mask there degrades the result. A first click on an
already-masked object therefore starts a fresh SAM mask for it.
"""
import base64
import io
from typing import List, Optional, Sequence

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

    # --- server ---------------------------------------------------------------------
    def server_info(self, refresh: bool = False) -> dict:
        if self._info is None or refresh:
            self._info = sam_request(self.http, 'GET', f'{self.api_url}/info', timeout=5).json()
        return self._info

    def describe(self) -> ModelDescriptor:
        return describe_sam(self.server_info(), 'clicker', self.api_url, prev_mask='ignored')

    def _upload(self, rgb: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format='PNG', compress_level=1)
        return sam_request(self.http, 'POST', f'{self.api_url}/images', timeout=UPLOAD_TIMEOUT_S,
                           files={'file': ('frame.png', buf.getvalue(), 'image/png')}
                           ).json()['image_id']

    def _predict(self, rgb: np.ndarray, clicks: Sequence, box) -> torch.Tensor:
        def post(ok):
            return sam_request(self.http, 'POST', f'{self.api_url}/predict', ok=ok,
                               json={'image_id': self.image_id, 'clicks': list(clicks),
                                     'box': box}, timeout=PREDICT_TIMEOUT_S)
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

    def reset_context(self):
        """Object changed: also forget the YOLO box."""
        self.unanchor()
        self.box = None
        self.box_image_id = None

    def _active_box(self):
        return self.box if self.box is not None and self.box_image_id == self.image_id else None

    def interact(self, image: torch.Tensor, x: int, y: int, is_positive: bool,
                 prev_mask: torch.Tensor = None) -> torch.Tensor:
        if self.image_id is None:
            self._rgb = _to_rgb_uint8(image)
            self.image_id = self._upload(self._rgb)
        self.clicks.append([float(x), float(y), 1 if is_positive else 0])
        try:
            return self._predict(self._rgb, self.clicks, self._active_box())
        except SamServerError:
            self.clicks.pop()
            raise

    def undo(self):
        if not self.clicks:
            return None
        self.clicks.pop()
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
