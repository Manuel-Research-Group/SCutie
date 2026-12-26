"""Verifica a integridade de events.jsonl (somente leitura).

  python scripts/event_log_check.py workspaces/<workspace>

Imprime um JSON com contagens, sessões anormais (sem session_end), cauda truncada, falhas de sequência
(seq reinicia em 1 a cada sessão) e se provenance.json bate com a reconstrução a partir do log.
Sai com 1 se houver seq_errors ou JSON inválido fora da última linha.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from gui.event_log.listeners.provenance import ProvenanceTracker  # noqa: E402


def _entries_of(tracker):
    return {f'{f}:{o}': e for (f, o), e in tracker._entries.items()}


def check(path: str) -> dict:
    log_path = os.path.join(path, 'events.jsonl')
    with open(log_path, 'r', encoding='utf-8') as fh:
        lines = fh.read().split('\n')
    while lines and not lines[-1].strip():
        lines.pop()

    envelopes, invalid_lines, truncated_tail = [], [], False
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            env = json.loads(line)
            if not isinstance(env, dict):
                raise ValueError('not an object')
            envelopes.append(env)
        except ValueError:
            if i == len(lines) - 1:
                truncated_tail = True
            else:
                invalid_lines.append(i + 1)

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
        if name == 'session_end':
            info['ended'] = True

    tracker = ProvenanceTracker.from_events(lines)
    prov_path = os.path.join(path, 'provenance.json')
    provenance_match = None
    if os.path.isfile(prov_path):
        try:
            with open(prov_path, 'r', encoding='utf-8') as fh:
                saved = json.load(fh).get('entries')
            provenance_match = saved == json.loads(json.dumps(_entries_of(tracker)))
        except (ValueError, AttributeError):
            provenance_match = False

    return {
        'n_lines': len(envelopes),
        'n_sessions': len(sessions),
        'abnormal_sessions': [s for s, i in sessions.items() if not i['ended']],
        'truncated_tail': truncated_tail,
        'invalid_lines': invalid_lines,
        'seq_errors': seq_errors,
        'offline_lines': offline,
        'counts': counts,
        'provenance_match': provenance_match,
        'skipped_lines': tracker.skipped_lines,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit('uso: event_log_check.py <workspace>')
    result = check(argv[0])
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result['seq_errors'] or result['invalid_lines'] else 0


if __name__ == '__main__':
    sys.exit(main())
