import importlib.util
import os

from tests._real_python import ROOT

_spec = importlib.util.spec_from_file_location(
    "event_log_parity", os.path.join(ROOT, "scripts", "event_log_parity.py"))
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)


def _write(root, rel, data):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)


def test_compare_ignores_log_files_and_reports_diffs(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    for root in (a, b):
        _write(root, "masks/0.png", b"same")
        _write(root, "clicks.json", b"{}")
    _write(a, "events.jsonl", b"x")          # only in a, excluded
    _write(b, "provenance.json", b"y")       # only in b, excluded
    _write(a, "masks/1.png", b"one")         # only in a
    _write(b, "soft_masks/1/0.png", b"s")    # only in b
    _write(a, "workspace_config.json", b"1")
    _write(b, "workspace_config.json", b"2")  # differs

    diffs = parity.compare_trees(a, b)

    assert diffs == [("masks/1.png", "only_in_a"), ("soft_masks/1/0.png", "only_in_b"),
                     ("workspace_config.json", "content")]


def test_compare_identical_trees(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    for root in (a, b):
        _write(root, "masks/0.png", b"same")
    assert parity.compare_trees(a, b) == []
    assert len(parity.list_files(a)) == 1


def _facts(log_on, **over):
    f = {"log_on": log_on, "n_masks": 10, "clicks_json": True, "propagated_frames": 9,
         "final_frame": parity.FINAL_FRAME, "reset_px_removed": 100,
         "events_exists": log_on, "provenance_exists": log_on,
         "events_lines": 28 if log_on else 0, "events_invalid": 0}
    f.update(over)
    return f


def _all(**on_over):
    return {"off_a": _facts(False), "off_b": _facts(False), "on": _facts(True, **on_over)}


def test_verdict_ok():
    assert parity.verdict([], [], _all()) == []


def test_verdict_diff_only_allowed_where_off_b_differs():
    d = [("masks/1.png", "content")]
    assert parity.verdict(d, d, _all()) == []
    fails = parity.verdict([], d, _all())
    assert len(fails) == 1 and "masks/1.png" in fails[0]


def test_verdict_rejects_vacuous_runs():
    for over, word in [({"n_masks": 0}, "masks"), ({"clicks_json": False}, "clicks.json"),
                       ({"propagated_frames": 0}, "propagation"),
                       ({"final_frame": parity.FINAL_FRAME + 1}, "final frame"),
                       ({"reset_px_removed": 0}, "reset"),
                       ({"events_exists": False}, "events.jsonl"),
                       ({"events_lines": 0}, "events.jsonl"),
                       ({"events_invalid": 1}, "invalid")]:
        fails = parity.verdict([], [], _all(**over))
        assert len(fails) == 1 and word in fails[0], (over, fails)


def test_verdict_rejects_log_files_in_off_runs():
    facts = _all()
    facts["off_b"] = _facts(False, events_exists=True, provenance_exists=True)
    fails = parity.verdict([], [], facts)
    assert len(fails) == 2 and all(f.startswith("off_b") for f in fails)


def test_workspace_facts_reads_workspace(tmp_path):
    ws = str(tmp_path / "on")
    _write(ws, "masks/000001.png", b"m")
    _write(ws, "clicks.json", b"{}")
    _write(ws, "events.jsonl", b'{"a": 1}\n\nnot json\n')
    m = {"log_on": True, "propagated_frames": 9, "final_frame": 2, "reset_px_removed": 5}
    f = parity.workspace_facts(ws, m)
    assert (f["n_masks"], f["clicks_json"], f["events_exists"], f["provenance_exists"],
            f["events_lines"], f["events_invalid"]) == (1, True, True, False, 2, 1)


def test_prepare_refuses_unmarked_dir(tmp_path):
    images = tmp_path / "img"
    for i in range(parity.RESET_FRAME + 1):
        _write(str(images), f"{i:06d}.jpg", b"x")
    ws = tmp_path / "out" / "on"
    _write(str(ws), "keep.txt", b"precious")
    import pytest
    with pytest.raises(SystemExit):
        parity._prepare(str(images), str(ws), 10)
    assert (ws / "keep.txt").read_bytes() == b"precious"
    (ws / "keep.txt").unlink()
    _write(str(ws), parity.MARKER, b"")
    _write(str(ws), "old.txt", b"stale")
    parity._prepare(str(images), str(ws), 10)
    assert not (ws / "old.txt").exists() and (ws / parity.MARKER).exists()
    assert len(os.listdir(ws / "images")) == parity.RESET_FRAME + 1
