"""HTTP API (FastAPI) for SAM-family click segmentation and mask propagation.

  GET  /info     backend descriptor (name, weights sha256, config) for the event log
  POST /images   multipart 'file' = lossless PNG  ->  {image_id, height, width}
  POST /predict  JSON {image_id, clicks: [[x, y, label], ...], box: [x1,y1,x2,y2] | null,
                 prior_png: base64 PNG of the object's existing mask | null}
                 ->  {height, width, score, mask_png} (8-bit probability PNG, base64)
                 404 when image_id is not (or no longer) embedded: upload it again.

  POST /propagation/start  npz {frames, images, masks, n_frames, reverse}: reference frames
  POST /propagation/step   npz {frame, image}  ->  label map PNG; frames must be consecutive
  POST /propagation/stop   frees its GPU memory
       One run at a time; starting another replaces it. 409 when no run is active.

Coordinates are original-image pixels; label 1 = positive, 0 = negative. Predictions are
a pure function of (image, box, clicks, prior): see session.run_prompts.
"""
import base64
import io
import threading
from dataclasses import asdict
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from pydantic import BaseModel, field_validator

from .backends import Backend
from .session import ImageEntry, ImageStore, image_id_of, run_prompts


class PredictRequest(BaseModel):
    image_id: str
    clicks: List[List[float]] = []
    box: Optional[List[float]] = None
    prior_png: Optional[str] = None

    @field_validator('clicks')
    @classmethod
    def _clicks(cls, v):
        for c in v:
            if len(c) != 3 or c[2] not in (0, 1):
                raise ValueError('each click is [x, y, label] with label 0 or 1')
        return v

    @field_validator('box')
    @classmethod
    def _box(cls, v):
        if v is not None and (len(v) != 4 or v[2] <= v[0] or v[3] <= v[1]):
            raise ValueError('box is [x1, y1, x2, y2] with x2 > x1 and y2 > y1')
        return v


def decode_prior(png: str, entry: ImageEntry) -> np.ndarray:
    try:
        mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(png))).convert('L')) > 127
    except Exception as exc:  # noqa: BLE001 - any decode failure is the client's
        raise HTTPException(400, f'cannot decode prior_png: {exc}') from exc
    if mask.shape != (entry.height, entry.width):
        raise HTTPException(422, f'prior_png is {mask.shape}, not the size of the image')
    return mask


def encode_prob_png(logits: np.ndarray) -> str:
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    buf = io.BytesIO()
    Image.fromarray(np.round(prob * 255).astype(np.uint8), mode='L').save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def read_npz(body: bytes, *keys) -> list:
    try:
        with np.load(io.BytesIO(body), allow_pickle=False) as z:
            return [z[k] for k in keys]
    except Exception as exc:  # noqa: BLE001 - any decode failure is the client's
        raise HTTPException(400, f'bad propagation request: {exc}') from exc


def create_app(backend: Backend, cache_images: int = 4) -> FastAPI:
    app = FastAPI(title='SCutie SAM click server')
    store = ImageStore(cache_images)
    lock = threading.Lock()  # one GPU, one model: serialize every call into it
    run = {'tracker': None}

    @app.get('/info')
    def info():
        return {**asdict(backend.info), 'cached_images': len(store.ids()),
                'propagation': backend.can_propagate}

    @app.post('/images')
    def upload(file: UploadFile = File(...)):
        try:
            rgb = np.asarray(Image.open(io.BytesIO(file.file.read())).convert('RGB'))
        except Exception as exc:  # noqa: BLE001 - any decode failure is the client's
            raise HTTPException(400, f'cannot decode image: {exc}') from exc
        image_id = image_id_of(rgb)
        with lock:
            if store.get(image_id) is None:
                store.put(image_id, ImageEntry(backend.set_image(rgb), *rgb.shape[:2]))
        return {'image_id': image_id, 'height': rgb.shape[0], 'width': rgb.shape[1]}

    @app.post('/predict')
    def predict(req: PredictRequest):
        with lock:
            entry = store.get(req.image_id)
            if entry is None:
                raise HTTPException(404, 'unknown image_id; upload the image again')
            for x, y, _ in req.clicks:
                if not (0 <= x < entry.width and 0 <= y < entry.height):
                    raise HTTPException(422, f'click ({x}, {y}) outside the image')
            if not req.clicks and req.box is None:
                raise HTTPException(422, 'need at least one click or a box')
            prior = None if req.prior_png is None else decode_prior(req.prior_png, entry)
            pred = run_prompts(backend, entry, [tuple(c) for c in req.clicks],
                               None if req.box is None else tuple(req.box), prior)
            return {'height': entry.height, 'width': entry.width,
                    'score': float(pred.scores[0]),
                    'mask_png': encode_prob_png(pred.mask_logits[0])}

    def _start(body: bytes):
        if not backend.can_propagate:
            raise HTTPException(501, f'{backend.info.name} cannot propagate masks')
        frames, images, masks, n, reverse = read_npz(body, 'frames', 'images', 'masks',
                                                     'n_frames', 'reverse')
        with lock:
            run['tracker'] = run['tracker'] or backend.tracker()
            try:
                run['tracker'].start({int(f): (i, m) for f, i, m in zip(frames, images, masks)},
                                     int(n), bool(reverse))
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except RuntimeError as exc:
                run['tracker'].stop()  # e.g. out of GPU memory: give back what it holds
                raise HTTPException(409, str(exc)) from exc

    def _step(body: bytes) -> bytes:
        frame, image = read_npz(body, 'frame', 'image')
        with lock:
            if run['tracker'] is None:
                raise HTTPException(409, 'no active propagation')
            try:
                labels = run['tracker'].step(int(frame), image)
            except RuntimeError as exc:
                run['tracker'].stop()
                raise HTTPException(409, str(exc)) from exc
        buf = io.BytesIO()
        Image.fromarray(labels).save(buf, format='PNG', compress_level=1)
        return buf.getvalue()

    @app.post('/propagation/start')
    async def propagation_start(request: Request):
        await run_in_threadpool(_start, await request.body())
        return {}

    @app.post('/propagation/step')
    async def propagation_step(request: Request):
        png = await run_in_threadpool(_step, await request.body())
        return Response(png, media_type='image/png')

    @app.post('/propagation/stop')
    def propagation_stop():
        with lock:
            if run['tracker'] is not None:
                run['tracker'].stop()
        return {}

    return app
