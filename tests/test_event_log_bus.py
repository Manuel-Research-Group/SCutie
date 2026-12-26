import json
from dataclasses import dataclass
from datetime import datetime, timezone

from gui.event_log.bus import EventBus
from gui.event_log.events import Event
from gui.event_log.listeners.jsonl_recorder import JsonlRecorder


@dataclass(kw_only=True)
class Dummy(Event):
    NAME = 'dummy'
    x: int = 0


def test_emit_inactive_is_noop():
    bus = EventBus()
    calls = []
    bus.subscribe(calls.append)
    bus.emit(Dummy(x=1))
    assert calls == []
    assert bus.active is False


def test_envelope_fields():
    ticks = iter([10.0, 10.5, 11.25])
    wall = datetime(2026, 12, 25, 10, 0, 0, 123000, tzinfo=timezone.utc)
    bus = EventBus(clock=lambda: next(ticks), wall=lambda: wall)
    got = []
    bus.subscribe(got.append)
    bus.start('s1')
    bus.set_model('clicker', 'ritm-1')
    bus.emit(Dummy(x=1))
    bus.emit(Dummy(x=2))
    assert got[0] == {
        'v': 1, 'seq': 1, 'event': 'dummy', 'source': 'user', 'session': 's1',
        'models': {'clicker': 'ritm-1'}, 't_mono': 0.5,
        'ts': wall.isoformat(timespec='milliseconds'), 'data': {'x': 1},
    }
    assert got[1]['seq'] == 2
    assert got[1]['t_mono'] == 1.25
    assert got[0]['models'] is not got[1]['models']


def test_listener_error_isolated():
    bus = EventBus()
    errors = []
    bus.on_error = errors.append
    second = []

    def boom(_):
        raise OSError('disk full')

    bus.subscribe(boom)
    bus.subscribe(second.append)
    bus.start('s')
    for _ in range(3):
        bus.emit(Dummy())
    assert len(second) == 3
    assert len(errors) == 1


def test_recorder_appends_lines(tmp_path):
    path = tmp_path / 'events.jsonl'
    envs = [{'seq': 1, 'data': {'a': 'é'}}, {'seq': 2, 'data': {}}]
    rec = JsonlRecorder(str(path))
    for e in envs:
        rec(e)
    rec.close()
    lines = path.read_text(encoding='utf-8').splitlines()
    assert [json.loads(l) for l in lines] == envs
    rec2 = JsonlRecorder(str(path))
    rec2({'seq': 3})
    rec2.close()
    assert len(path.read_text(encoding='utf-8').splitlines()) == 3


def test_recorder_creates_file_lazily(tmp_path):
    path = tmp_path / 'events.jsonl'
    rec = JsonlRecorder(str(path))
    rec.close()
    assert not path.exists()


@dataclass(kw_only=True)
class BadData(Event):
    NAME = 'bad'

    def data(self):
        raise TypeError('not serialisable')


def test_emit_envelope_error_isolated():
    bus = EventBus()
    errors, got = [], []
    bus.on_error = errors.append
    bus.subscribe(got.append)
    bus.start('s')
    bus.emit(BadData())
    bus.emit(Dummy(x=1))
    assert len(errors) == 1 and [e['data'] for e in got] == [{'x': 1}]


def test_start_resets_models():
    bus = EventBus()
    got = []
    bus.subscribe(got.append)
    bus.set_model('clicker', 'old')
    bus.start('s')
    bus.emit(Dummy())
    assert got[0]['models'] == {}


def test_report_error_public_once():
    bus = EventBus()
    errors = []
    bus.on_error = errors.append
    bus.report_error('a')
    bus.report_error('b')
    assert errors == ['a']


def test_recorder_repairs_missing_trailing_newline(tmp_path):
    path = tmp_path / 'events.jsonl'
    path.write_text('{"seq": 1}\n{"seq": 2, "da', encoding='utf-8')  # crash mid-write
    rec = JsonlRecorder(str(path))
    rec({'seq': 1, 'event': 'session_start'})
    rec({'seq': 2})
    rec.close()
    lines = path.read_text(encoding='utf-8').split('\n')
    assert lines == ['{"seq": 1}', '{"seq": 2, "da', '{"seq": 1, "event": "session_start"}',
                     '{"seq": 2}', '']


def test_recorder_no_repair_when_tail_is_clean_or_empty(tmp_path):
    path = tmp_path / 'events.jsonl'
    path.write_text('', encoding='utf-8')
    rec = JsonlRecorder(str(path))
    rec({'seq': 1})
    rec.close()
    assert path.read_text(encoding='utf-8') == '{"seq": 1}\n'
    rec = JsonlRecorder(str(path))
    rec({'seq': 2})
    rec.close()
    assert path.read_text(encoding='utf-8') == '{"seq": 1}\n{"seq": 2}\n'
