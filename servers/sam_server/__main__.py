"""python -m servers.sam_server --model sam3 [--port 7263]

Run from the repository root inside the 'sam3' conda env (servers/sam_server/environment.yml).
Binds to 127.0.0.1 only.
"""
import argparse
import logging


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=['sam3', 'sam2.1', 'fake'])
    ap.add_argument('--checkpoint', help='weights file; sam3 defaults to HF facebook/sam3')
    ap.add_argument('--sam2-config', help='override the Hydra config for sam2.1')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=7263)
    ap.add_argument('--cache-images', type=int, default=4,
                    help='embedded images kept on the GPU (LRU)')
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    import uvicorn

    from .app import create_app
    from .backends import load_backend

    backend = load_backend(args.model, args.checkpoint, args.sam2_config, args.device)
    logging.info('loaded %s (%s)', backend.info.name, backend.info.weights_path or 'no weights')
    uvicorn.run(create_app(backend, args.cache_images), host=args.host, port=args.port,
                workers=1)


if __name__ == '__main__':
    main()
