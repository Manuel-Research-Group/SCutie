"""Qt-free model behind the inspector's object list."""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ObjectEntry:
    obj_id: int
    label: str
    color: tuple[int, int, int]
    connected: bool


def build_entries(num_objects: int, labels: dict, connections: dict, active: int,
                  palette) -> list[ObjectEntry]:
    peers = frozenset(connections.get(active, ()))
    n = len(palette)
    return [
        ObjectEntry(i, labels.get(i) or "", tuple(map(int, palette[i % n])), i in peers)
        for i in range(1, num_objects + 1)
    ]


def filter_entries(entries: list[ObjectEntry], query: str) -> list[ObjectEntry]:
    q = query.strip().lower()
    if not q:
        return list(entries)
    return [e for e in entries if q in str(e.obj_id) or q in e.label.lower()]


def row_text(e: ObjectEntry) -> str:
    return f"{e.obj_id} · {e.label or '—'}"


def connection_action(clicked: int, active: int,
                      ctrl: bool) -> Literal["select", "connect", "ignore"]:
    if ctrl:
        return "select"
    if clicked == active:
        return "ignore"
    return "connect"
