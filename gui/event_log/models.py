"""Model descriptors for the event log (stdlib only)."""
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

_sha_cache: dict = {}


def file_sha256(path: str) -> str:
    ap = os.path.abspath(path)
    st = os.stat(ap)
    key = (ap, st.st_size, st.st_mtime)
    if key not in _sha_cache:
        h = hashlib.sha256()
        with open(ap, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        _sha_cache[key] = h.hexdigest()
    return _sha_cache[key]


def _plain(v):
    if isinstance(v, Mapping):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):  # incl. omegaconf ListConfig
        return [_plain(x) for x in v]
    return v


@dataclass
class ModelDescriptor:
    role: str
    name: str
    impl: str
    weights_path: str
    weights_sha256: str
    weights_bytes: int
    config: dict = field(default_factory=dict)
    device: str = 'cpu'

    @property
    def id(self) -> str:
        canon = json.dumps(asdict(self), sort_keys=True, default=str)
        return f'{self.name}-{hashlib.sha256(canon.encode()).hexdigest()[:8]}'

    def to_dict(self) -> dict:
        d = asdict(self)
        d['id'] = self.id
        return d


def _weights(path):
    if path and os.path.isfile(path):
        return file_sha256(path), os.path.getsize(path)
    return '', 0


_CUTIE_KEYS = ('model', 'amp', 'max_internal_size', 'mem_every', 'top_k',
               'stagger_updates', 'chunk_size', 'use_long_term', 'max_mem_frames',
               'long_term')


def describe_cutie(cfg, device: str) -> ModelDescriptor:
    path = cfg['weights']
    sha, size = _weights(path)
    config = {k: _plain(cfg[k]) for k in _CUTIE_KEYS if k in cfg}
    return ModelDescriptor(role='propagator', name='cutie', impl='cutie',
                           weights_path=path, weights_sha256=sha, weights_bytes=size,
                           config=config, device=device)


def describe_ritm(weights_path: str, fast_mode: bool, zoomin_params: dict,
                  predictor: str, device: str) -> ModelDescriptor:
    sha, size = _weights(weights_path)
    return ModelDescriptor(
        role='clicker', name='ritm', impl='ritm', weights_path=weights_path,
        weights_sha256=sha, weights_bytes=size,
        config={'fast_mode': fast_mode, 'zoomin_params': _plain(zoomin_params),
                'predictor': predictor},
        device=device)


def describe_sam(info: dict, role: str, url: str, **config) -> ModelDescriptor:
    """``info`` is the /info answer of servers/sam_server."""
    return ModelDescriptor(
        role=role, name=info['name'], impl=f"sam-server/{info['impl']}",
        weights_path=info.get('weights_path', ''), weights_sha256=info.get('weights_sha256', ''),
        weights_bytes=int(info.get('weights_bytes', 0)),
        config={**info.get('config', {}), 'url': url, **config}, device=info.get('device', ''))
