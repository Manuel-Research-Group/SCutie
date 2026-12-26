"""Verifica a integridade de events.jsonl (somente leitura).

  python scripts/event_log_check.py workspaces/<workspace>

Imprime um JSON com contagens, sessões anormais (sem session_end), cauda truncada, falhas de sequência
(seq reinicia em 1 a cada sessão) e se provenance.json bate com a reconstrução a partir do log.
Uma linha inválida seguida de session_start ou de uma linha offline é o fragmento de uma sessão que
caiu no meio da escrita: vai para truncated_before_resume, não para invalid_lines.
Sai com 1 se houver seq_errors ou invalid_lines; com 2 se não houver events.jsonl.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from gui.event_log.events import SessionEnd, SessionStart  # noqa: E402
from gui.event_log.listeners.provenance import ProvenanceTracker  # noqa: E402
from gui.event_log.session import EVENTS_FILE, PROVENANCE_FILE  # noqa: E402


def _is_resume(env) -> bool:
    """A line that starts writing after a crash: a new session or an offline script."""
    return isinstance(env, dict) and (env.get('event') == SessionStart.NAME
                                      or env.get('source') == 'offline')


def check(path: str) -> dict:
    log_path = os.path.join(path, EVENTS_FILE)
    with open(log_path, 'r', encoding='utf-8') as fh:
        lines = fh.read().split('\n')
    while lines and not lines[-1].strip():
        lines.pop()

    parsed = []  # (line number, envelope or None if invalid), blank lines skipped
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            env = json.loads(line)
            if not isinstance(env, dict):
                raise ValueError('not an object')
        except ValueError:
            env = None
        parsed.append((i + 1, env))

    envelopes, invalid_lines, truncated_before_resume, truncated_tail = [], [], [], False
    for k, (n, env) in enumerate(parsed):
        if env is not None:
            envelopes.append(env)
        elif k == len(parsed) - 1:
            truncated_tail = True
        elif _is_resume(parsed[k + 1][1]):
            truncated_before_resume.append(n)
        else:
            invalid_lines.append(n)

    counts, offline, sessions, seq_errors = {}, 0, {}, []
    for env in envelopes:
        name = env.get('event')
        counts[name] = counts.get(name, 0) + 1
        if env.get('source') == 'offline':
            offline += 1
            continue
        sid = env.get('session')
        info = sessions.setdefault(sid, {'last': 0, 'ended': False})
        seq = env.get('seq')
        if seq != info['last'] + 1:
            seq_errors.append({'session': sid, 'expected': info['last'] + 1, 'got': seq})
        if isinstance(seq, int):
            info['last'] = seq
        else:
            info['last'] += 1
        if name == SessionEnd.NAME:
            info['ended'] = True

    tracker = ProvenanceTracker.from_events(lines)
    prov_path = os.path.join(path, PROVENANCE_FILE)
    provenance_match = None
    if os.path.isfile(prov_path):
        try:
            with open(prov_path, 'r', encoding='utf-8') as fh:
                saved = json.load(fh).get('entries')
            rebuilt = json.loads(json.dumps(tracker.entries_payload()))
            # files saved before 2026-12-26 have no 'model'; that alone is not a mismatch
            saved = {k: {'model': rebuilt.get(k, {}).get('model'), **v} for k, v in saved.items()}
            provenance_match = saved == rebuilt
        except (ValueError, AttributeError):
            provenance_match = False

    return {
        'n_lines': len(envelopes),
        'n_sessions': len(sessions),
        'abnormal_sessions': [s for s, i in sessions.items() if not i['ended']],
        'truncated_tail': truncated_tail,
        'truncated_before_resume': truncated_before_resume,
        'invalid_lines': invalid_lines,
        'seq_errors': seq_errors,
        'offline_lines': offline,
        'counts': counts,
        'provenance_match': provenance_match,
        'skipped_lines': tracker.skipped_lines,
        'provenance_first_error': tracker.first_error,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit('uso: event_log_check.py <workspace>')
    log_path = os.path.join(argv[0], EVENTS_FILE)
    if not os.path.isfile(log_path):
        print(f'{EVENTS_FILE} não encontrado: {log_path}', file=sys.stderr)
        return 2
    result = check(argv[0])
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result['seq_errors'] or result['invalid_lines'] else 0


if __name__ == '__main__':
    sys.exit(main())
