import json
import os
import subprocess
import sys
import tempfile

import pytest

from tests._real_python import ROOT

CHECK = os.path.join(ROOT, "scripts", "event_log_check.py")
MERGE = os.path.join(ROOT, "scripts", "merge_objects.py")


def _env(seq, event, session="s1", source="system", data=None):
    return json.dumps({"v": 1, "seq": seq, "ts": "t", "t_mono": 0.0, "session": session,
                       "event": event, "source": source, "models": {}, "data": data or {}})


def _ws(tmp, lines, tail=""):
    with open(os.path.join(tmp, "events.jsonl"), "w") as f:
        f.write("\n".join(lines) + "\n" + tail)
    return tmp


def _check(ws):
    r = subprocess.run([sys.executable, CHECK, ws], capture_output=True, text=True)
    return r.returncode, (json.loads(r.stdout) if r.stdout else None), r


def test_check_ok_two_sessions_and_offline():
    with tempfile.TemporaryDirectory() as tmp:
        lines = [_env(1, "session_start"), _env(2, "session_end"),
                 _env(1, "session_start", "s2"), _env(2, "session_end", "s2"),
                 json.dumps({"v": 1, "seq": None, "session": None, "event": "offline_edit", "source": "offline"})]
        rc, out, _ = _check(_ws(tmp, lines))
        assert rc == 0
        assert out["n_sessions"] == 2 and out["abnormal_sessions"] == []
        assert out["offline_lines"] == 1 and out["seq_errors"] == []
        assert out["counts"]["session_start"] == 2
        assert out["provenance_match"] is None and out["skipped_lines"] == 0


def test_check_truncated_last_line():
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, _ = _check(_ws(tmp, [_env(1, "session_start"), _env(2, "session_end")], '{"v": 1, "se'))
        assert rc == 0
        assert out["truncated_tail"] is True
        assert out["skipped_lines"] == 1


def test_check_seq_gap():
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, _ = _check(_ws(tmp, [_env(1, "session_start"), _env(2, "click"), _env(4, "session_end")]))
        assert rc == 1
        assert out["seq_errors"]


def test_check_invalid_json_mid_file():
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, _ = _check(_ws(tmp, [_env(1, "session_start"), "{broken", _env(2, "session_end")]))
        assert rc == 1 and out["invalid_lines"] == [2]


def test_check_abnormal_session():
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, _ = _check(_ws(tmp, [_env(1, "session_start"), _env(2, "click")]))
        assert rc == 0
        assert out["abnormal_sessions"] == ["s1"]


def test_check_provenance_match_and_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        lines = [_env(1, "session_start"),
                 _env(2, "mask_imported", data={"frames": [1], "objs": [2]}),
                 _env(3, "session_end")]
        _ws(tmp, lines)
        entry = {"source": "import", "run_id": None, "edited_after_propagation": False, "ops": []}
        prov = os.path.join(tmp, "provenance.json")
        with open(prov, "w") as f:
            json.dump({"v": 1, "entries": {"1:2": entry}}, f)
        assert _check(tmp)[1]["provenance_match"] is True
        with open(prov, "w") as f:
            json.dump({"v": 1, "entries": {}}, f)
        before = open(prov).read()
        assert _check(tmp)[1]["provenance_match"] is False
        assert open(prov).read() == before


MERGE_SETUP = '''
import json, os, sys
import numpy as np
from PIL import Image
ws = sys.argv[1]
os.makedirs(ws + "/masks")
m = Image.fromarray(np.array([[0, 1, 2]], dtype=np.uint8), mode="P")
m.putpalette([0] * 768)
m.save(ws + "/masks/0000001.png")
def w(n, d): json.dump(d, open(ws + "/" + n, "w"))
w("object_labels.json", {"1": "A", "2": "B"})
w("connections.json", {"1": [2], "2": [1]})
w("possible_connections.json", {"1": 1, "2": 1})
'''


@pytest.mark.parametrize("with_log", [True, False])
def test_merge_appends_offline_edit_only_if_log_exists(with_log):
    with tempfile.TemporaryDirectory() as tmp:
        ws = os.path.join(tmp, "ws")
        subprocess.run([sys.executable, "-c", MERGE_SETUP, ws], check=True)
        log = os.path.join(ws, "events.jsonl")
        if with_log:
            with open(log, "w") as f:
                f.write(_env(1, "session_start") + "\n")
        r = subprocess.run([sys.executable, MERGE, "--workspace", ws, "--merge", "1:2"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        if not with_log:
            assert not os.path.exists(log)
            return
        lines = open(log).read().splitlines()
        assert len(lines) == 2
        e = json.loads(lines[1])
        assert e["event"] == "offline_edit" and e["source"] == "offline"
        assert e["seq"] is None and e["session"] is None and e["t_mono"] is None and e["models"] == {}
        assert e["data"] == {"script": "merge_objects.py",
                             "argv": ["--workspace", ws, "--merge", "1:2"], "ids": [1, 2]}
        assert _check(ws)[1]["offline_lines"] == 1


def test_check_truncated_fragment_before_session_start_is_resume():
    with tempfile.TemporaryDirectory() as tmp:
        lines = [_env(1, "session_start"), '{"v": 1, "se',
                 _env(1, "session_start", "s2"), _env(2, "session_end", "s2")]
        rc, out, _ = _check(_ws(tmp, lines))
        assert rc == 0
        assert out["truncated_before_resume"] == [2] and out["invalid_lines"] == []
        assert out["abnormal_sessions"] == ["s1"]


def test_check_truncated_fragment_before_offline_line_is_resume():
    with tempfile.TemporaryDirectory() as tmp:
        offline = json.dumps({"v": 1, "seq": None, "session": None, "event": "offline_edit",
                              "source": "offline"})
        lines = [_env(1, "session_start"), '{"v": 1, "se', offline, "{broken", _env(2, "click")]
        rc, out, _ = _check(_ws(tmp, lines))
        assert rc == 1
        assert out["truncated_before_resume"] == [2] and out["invalid_lines"] == [4]


def test_check_missing_log_exits_2_without_traceback():
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, r = _check(tmp)
        assert rc == 2 and out is None
        assert "events.jsonl" in r.stderr and "Traceback" not in r.stderr


def test_check_reports_provenance_first_error():
    with tempfile.TemporaryDirectory() as tmp:
        lines = [_env(1, "session_start"), _env(2, "click", data={"frame": 1}),
                 _env(3, "session_end")]
        rc, out, _ = _check(_ws(tmp, lines))
        assert rc == 0 and out["skipped_lines"] == 1
        assert "KeyError" in out["provenance_first_error"]
