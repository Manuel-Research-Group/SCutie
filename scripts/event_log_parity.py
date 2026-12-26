"""Paridade do event log: a mesma sessão com o log desligado (2x) e ligado (1x).

  QT_QPA_PLATFORM=offscreen python scripts/event_log_parity.py --images <dir> --out <dir>

Rodar no env do GUI (cutie-with-point-negative-point-tracking). Para cada execução (off_a, off_b,
on) cria um workspace novo em <out>/<nome> com cópias dos primeiros --n-frames quadros de --images
e workspace_config.json {"scale_factor": 1.0} (o diálogo de escala bloquearia sem tela), e roda
um processo próprio com seeds fixas que aplica a mesma sequência no MainController: 2 cliques
positivos e 1 negativo, um traço de pincel de 3 pontos, propagação para frente até o fim,
reset do objeto num quadro e troca de quadro. Depois compara byte a byte todos os arquivos dos
workspaces, exceto events.jsonl e provenance.json, e mede o custo do log (cliques, emit e
quadros de propagação). Métricas por execução ficam em <out>/<nome>.metrics.json.

O diretório de origem só é lido. Só apaga em <out> workspaces que ele mesmo criou (arquivo
.event_log_parity). Sai com 1 se off_a vs on tiver diff em algum arquivo que não difere também em
off_a vs off_b, ou se a sessão não produziu dados (sem máscaras, sem clicks.json, propagação parada,
reset sem efeito, log ausente ou inválido na execução ligada ou presente nas desligadas).
"""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from gui.event_log.events import PropagationFrame  # noqa: E402
from gui.event_log.session import EVENTS_FILE, LOG_FILES, PROVENANCE_FILE  # noqa: E402

EXCLUDED = set(LOG_FILES)
MARKER = '.event_log_parity'  # marca os workspaces criados por este script (só esses são apagados)
RUNS = (('off_a', False), ('off_b', False), ('on', True))

# sequência fixa (coordenadas de imagem; quadros 1920x1080)
CLICKS = (('left', 900, 500), ('left', 1000, 520), ('right', 950, 510))
BRUSH = ((1300, 700), (1320, 705), (1340, 710))
RESET_FRAME, FINAL_FRAME = 5, 2


def list_files(root: str) -> dict:
    """{caminho relativo: sha256} de todos os arquivos, exceto os do log."""
    out = {}
    for d, _, files in os.walk(root):
        for name in files:
            p = os.path.join(d, name)
            rel = os.path.relpath(p, root).replace(os.sep, '/')
            if rel in EXCLUDED:
                continue
            with open(p, 'rb') as fh:
                out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def compare_trees(a: str, b: str) -> list:
    """[(rel, 'only_in_a' | 'only_in_b' | 'content')], ordenado por caminho."""
    fa, fb = list_files(a), list_files(b)
    diffs = []
    for rel in sorted(set(fa) | set(fb)):
        if rel not in fb:
            diffs.append((rel, 'only_in_a'))
        elif rel not in fa:
            diffs.append((rel, 'only_in_b'))
        elif fa[rel] != fb[rel]:
            diffs.append((rel, 'content'))
    return diffs


def _stats(values: list) -> dict:
    if not values:
        return {'n': 0}
    return {'n': len(values), 'mean': round(statistics.fmean(values), 3),
            'median': round(statistics.median(values), 3), 'max': round(max(values), 3)}


# ---------------------------------------------------------------- execução (processo filho)

def _run_child(ws: str, log_on: bool, metrics_path: str) -> None:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import random

    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from PySide6.QtWidgets import QApplication

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_grad_enabled(False)

    from gui.main_controller import MainController

    initialize_config_dir(version_base='1.3.2', config_dir=os.path.join(REPO, 'cutie/config'),
                          job_name='gui')
    cfg = compose(config_name='gui_config')
    with open_dict(cfg):
        cfg.update(images=None, video=None, workspace=ws, num_objects=2,
                   workspace_init_only=False, event_log=log_on,
                   device='cuda' if torch.cuda.is_available() else 'cpu')
    app = QApplication([])
    ex = MainController(cfg)
    app.processEvents()

    emit_ms, audit_ms = [], []
    log_active = bool(ex.bus.active)
    if log_active:  # mede só o emit; o comportamento do bus não muda
        real_emit = ex.bus.emit

        def timed_emit(event):
            t0 = time.perf_counter()
            try:
                return real_emit(event)
            finally:
                emit_ms.append((time.perf_counter() - t0) * 1000)
        ex.bus.emit = timed_emit

        # custo total do caminho de auditoria (medidas + emit), só chamadas mais externas
        depth = [0]

        def timed(real, sink):
            def wrapper(fn):
                caller = sys._getframe(1).f_code.co_name
                depth[0] += 1
                t0 = time.perf_counter()
                try:
                    return real(fn)
                finally:
                    depth[0] -= 1
                    if depth[0] == 0:
                        sink.append([caller, (time.perf_counter() - t0) * 1000])
            return wrapper
        ex._log = timed(ex._log, audit_ms)
        ex._log_capture = timed(ex._log_capture, audit_ms)

    def sync():
        app.processEvents()
        ex.res_man.save_queue.join()

    click_ms = []
    for button, x, y in CLICKS:
        t0 = time.perf_counter()
        ex.click_fn(button, x, y)
        click_ms.append((time.perf_counter() - t0) * 1000)
        sync()

    ex.set_selection_tool('brush')
    brush_ms = []
    for x, y in BRUSH:
        t0 = time.perf_counter()
        ex.apply_brush(x, y, False)
        brush_ms.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    ex.finish_brush_stroke()
    finish_ms = (time.perf_counter() - t0) * 1000
    ex.set_selection_tool('click')
    sync()

    start_ti = ex.curr_ti
    t0 = time.perf_counter()
    ex.on_forward_propagation()
    prop_ms = (time.perf_counter() - t0) * 1000
    n_prop = ex.curr_ti - start_ti
    sync()

    ex.gui.tl_slider.setValue(RESET_FRAME)
    sync()
    reset_obj = ex.curr_object
    reset_before = int(np.count_nonzero(ex.curr_mask == reset_obj))
    ex.on_reset_object()
    reset_px_removed = reset_before - int(np.count_nonzero(ex.curr_mask == reset_obj))
    sync()
    ex.gui.tl_slider.setValue(FINAL_FRAME)
    sync()

    ex.on_app_closing('parity')
    sync()
    metrics = {'bus_active': log_active, 'log_on': log_on,
               'click_ms': click_ms, 'brush_ms': brush_ms, 'finish_brush_ms': finish_ms,
               'propagation_wall_ms': prop_ms, 'propagated_frames': n_prop,
               'reset_px_removed': reset_px_removed,
               'emit_ms': emit_ms, 'audit_ms': audit_ms, 'final_frame': int(ex.curr_ti)}
    with open(metrics_path, 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, indent=1)
    sys.stdout.flush()
    os._exit(0)  # evita travar no teardown de Qt/threads de salvamento


# ---------------------------------------------------------------- orquestração

def _prepare(images: str, ws: str, n_frames: int) -> None:
    if os.path.exists(ws):
        if not os.path.isfile(os.path.join(ws, MARKER)):
            sys.exit(f'{ws} exists and was not created by this script (no {MARKER}); '
                     'refusing to delete it — choose another --out')
        shutil.rmtree(ws)
    os.makedirs(os.path.join(ws, 'images'))
    with open(os.path.join(ws, MARKER), 'w', encoding='utf-8') as fh:
        fh.write('created by scripts/event_log_parity.py\n')
    names = sorted(n for n in os.listdir(images)
                   if n.lower().endswith(('.jpg', '.jpeg', '.png')))[:n_frames]
    if len(names) < RESET_FRAME + 1:
        sys.exit(f'need at least {RESET_FRAME + 1} frames in {images}')
    for n in names:
        shutil.copyfile(os.path.join(images, n), os.path.join(ws, 'images', n))
    with open(os.path.join(ws, 'workspace_config.json'), 'w', encoding='utf-8') as fh:
        json.dump({'scale_factor': 1.0}, fh, indent=4)


def _propagation_frame_ms(ws: str) -> list:
    out = []
    with open(os.path.join(ws, EVENTS_FILE), encoding='utf-8') as fh:
        for line in fh:
            env = json.loads(line)
            if env.get('event') == PropagationFrame.NAME:
                out.append(float(env['data']['ms']))
    return out


def workspace_facts(ws: str, metrics: dict) -> dict:
    """O que a verificação precisa saber de uma execução (lê só o workspace e as métricas)."""
    mask_dir = os.path.join(ws, 'masks')
    events = os.path.join(ws, EVENTS_FILE)
    facts = {
        'log_on': bool(metrics['log_on']),
        'n_masks': (sum(1 for n in os.listdir(mask_dir) if n.endswith('.png'))
                    if os.path.isdir(mask_dir) else 0),
        'clicks_json': os.path.isfile(os.path.join(ws, 'clicks.json')),
        'propagated_frames': int(metrics['propagated_frames']),
        'final_frame': int(metrics['final_frame']),
        'reset_px_removed': int(metrics['reset_px_removed']),
        'events_exists': os.path.exists(events),
        'provenance_exists': os.path.exists(os.path.join(ws, PROVENANCE_FILE)),
        'events_lines': 0, 'events_invalid': 0,
    }
    if facts['events_exists']:
        with open(events, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if not line.strip():
                    continue
                facts['events_lines'] += 1
                try:
                    json.loads(line)
                except ValueError:
                    facts['events_invalid'] += 1
    return facts


def verdict(base: list, test: list, facts: dict) -> list:
    """Falhas (lista vazia = paridade ok). base/test: diffs off_a×off_b e off_a×on.

    Além dos diffs, exige que a sessão tenha de fato produzido dados em cada execução, para o
    0 diffs não passar no vazio, e que o log exista só na execução ligada.
    """
    failures = []
    # GPU não determinística: on só pode diferir de off_a onde off_b também difere
    extra = sorted(set(test) - set(base))
    if extra:
        failures.append(f'on differs from off_a beyond off_b: {extra}')
    for name, f in facts.items():
        if f['n_masks'] < 1:
            failures.append(f'{name}: no masks/*.png')
        if not f['clicks_json']:
            failures.append(f'{name}: no clicks.json')
        if f['propagated_frames'] <= 0:
            failures.append(f'{name}: propagation did not advance')
        if f['final_frame'] != FINAL_FRAME:
            failures.append(f'{name}: final frame {f["final_frame"]} != {FINAL_FRAME}')
        if f['reset_px_removed'] <= 0:
            failures.append(f'{name}: reset removed no pixels')
        if f['log_on']:
            if not f['events_exists'] or f['events_lines'] == 0:
                failures.append(f'{name}: events.jsonl missing or empty')
            elif f['events_invalid']:
                failures.append(f'{name}: {f["events_invalid"]} invalid events.jsonl lines')
        else:
            if f['events_exists']:
                failures.append(f'{name}: events.jsonl written with the log off')
            if f['provenance_exists']:
                failures.append(f'{name}: provenance.json written with the log off')
    return failures


def _cost(metrics: dict, out: str) -> dict:
    report = {}
    for name, m in metrics.items():
        n = max(m['propagated_frames'], 1)
        report[name] = {'click_ms': _stats(m['click_ms']), 'brush_ms': _stats(m['brush_ms']),
                        'finish_brush_ms': round(m['finish_brush_ms'], 3),
                        'propagation_wall_ms': round(m['propagation_wall_ms'], 1),
                        'propagation_wall_ms_per_frame': round(m['propagation_wall_ms'] / n, 3)}
        if m['emit_ms']:
            report[name]['emit_ms'] = _stats(m['emit_ms'])
            report[name]['audit_call_ms'] = _stats([ms for _, ms in m['audit_ms']])
            by_site = {}
            for site, ms in m['audit_ms']:
                by_site.setdefault(site, []).append(ms)
            report[name]['audit_ms_by_site'] = {
                site: {'n': len(v), 'total': round(sum(v), 3), 'max': round(max(v), 3)}
                for site, v in sorted(by_site.items(), key=lambda kv: -sum(kv[1]))}
            report[name]['propagation_frame_ms_logged'] = _stats(
                _propagation_frame_ms(os.path.join(out, name)))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--images')
    ap.add_argument('--out')
    ap.add_argument('--n-frames', type=int, default=10)
    ap.add_argument('--_child', nargs=3, metavar=('WS', 'ON', 'METRICS'), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args._child:
        ws, on, metrics_path = args._child
        _run_child(ws, on == 'on', metrics_path)
        return 0
    if not args.images or not args.out:
        ap.error('--images and --out are required')

    images, out = os.path.realpath(args.images), os.path.realpath(args.out)
    if out == images or out.startswith(images + os.sep) or images.startswith(out + os.sep):
        sys.exit('--out must not overlap --images')
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    metrics = {}
    for name, on in RUNS:
        ws = os.path.join(out, name)
        metrics_path = os.path.join(out, f'{name}.metrics.json')
        _prepare(images, ws, args.n_frames)
        if os.path.exists(metrics_path):
            os.remove(metrics_path)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--_child', ws,
                            'on' if on else 'off', metrics_path], env=env)
        if r.returncode != 0 or not os.path.exists(metrics_path):
            sys.exit(f'run {name} failed (exit {r.returncode})')
        with open(metrics_path, encoding='utf-8') as fh:
            metrics[name] = json.load(fh)
        if metrics[name]['bus_active'] != on:
            sys.exit(f'run {name}: event log active={metrics[name]["bus_active"]}, expected {on}')

    base = compare_trees(os.path.join(out, 'off_a'), os.path.join(out, 'off_b'))
    test = compare_trees(os.path.join(out, 'off_a'), os.path.join(out, 'on'))
    n_files = len(list_files(os.path.join(out, 'off_a')))
    print(f'compared files: {n_files}')
    print(f'off_a vs off_b: {len(base)} diffs')
    print(f'off_a vs on: {len(test)} diffs')
    for rel, kind in test:
        print(f'  {kind}: {rel}')
    facts = {name: workspace_facts(os.path.join(out, name), metrics[name]) for name, _ in RUNS}
    failures = verdict(base, test, facts)
    print(json.dumps({'facts': facts}, indent=1))
    for msg in failures:
        print(f'FAIL: {msg}')
    print('PARITY: FAIL' if failures else 'PARITY: OK')
    if failures:
        return 1
    print(json.dumps({'cost': _cost(metrics, out)}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
