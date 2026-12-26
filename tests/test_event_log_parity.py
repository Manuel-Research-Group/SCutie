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
