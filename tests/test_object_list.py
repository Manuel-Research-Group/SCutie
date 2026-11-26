from gui.object_list import (ObjectEntry, build_entries, connection_action, filter_entries,
                             row_text)

PALETTE = [(i, i, i) for i in range(256)]


def _entries():
    labels = {1: "GateValve", 3: "WaferButterflyValve", 12: "Pipe"}
    return build_entries(50, labels, {1: [2, "pipe"]}, 1, PALETTE)


def test_build_entries_covers_all_objects_with_labels_and_connections():
    es = build_entries(50, {1: "GateValve"}, {1: [2, "pipe"]}, 1, PALETTE)
    assert len(es) == 50
    assert es[0].obj_id == 1 and es[0].label == "GateValve"
    assert es[0].color == (1, 1, 1)
    assert es[1].connected is True
    assert es[2].connected is False
    assert es[5].label == ""


def test_filter_by_class_is_case_insensitive_substring():
    ids = [e.obj_id for e in filter_entries(_entries(), "valve")]
    assert ids == [1, 3]


def test_filter_by_id_substring():
    ids = [e.obj_id for e in filter_entries(_entries(), "12")]
    assert ids == [12]


def test_blank_query_returns_everything():
    assert len(filter_entries(_entries(), "  ")) == 50


def test_row_text_shows_dash_for_missing_label():
    assert row_text(ObjectEntry(7, "", (0, 0, 0), False)) == "7 · —"
    assert row_text(ObjectEntry(1, "GateValve", (0, 0, 0), False)) == "1 · GateValve"


def test_connection_action():
    assert connection_action(4, 4, False) == "ignore"
    assert connection_action(12, 4, False) == "connect"
    assert connection_action(12, 4, True) == "select"
