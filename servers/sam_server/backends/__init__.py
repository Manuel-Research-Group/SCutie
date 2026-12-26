from .base import Backend, BackendInfo, Prediction


def load_backend(model: str, checkpoint: str = None, sam2_config: str = None,
                 device: str = 'cuda') -> Backend:
    if model == 'sam3':
        from .sam3_backend import Sam3Backend
        return Sam3Backend(checkpoint=checkpoint, device=device)
    if model == 'sam2.1':
        from .sam2_backend import Sam2Backend
        if not checkpoint:
            raise ValueError('sam2.1 needs --checkpoint (e.g. gui/sam2/checkpoints/'
                             'sam2.1_hiera_large.pt)')
        return Sam2Backend(checkpoint=checkpoint, config=sam2_config, device=device)
    if model == 'fake':
        from .fake import FakeBackend
        return FakeBackend()
    raise ValueError(f'unknown model {model!r}; choose sam3, sam2.1 or fake')


__all__ = ['Backend', 'BackendInfo', 'Prediction', 'load_backend']
