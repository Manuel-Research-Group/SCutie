"""Qt-free helpers for the one-click screenshot button (figures for papers/dissertation)."""
from pathlib import Path

PARTS = ("canvas", "inspector", "window")


def screenshot_paths(folder: Path, frame: int, obj: int, mode: str) -> dict[str, Path]:
    """One PNG per part, named after frame/object/mode; a numeric suffix avoids overwriting."""
    folder = Path(folder)
    stem = f"f{frame:04d}_obj{obj}_{mode}"
    candidate, n = stem, 1
    while any((folder / f"{candidate}_{part}.png").exists() for part in PARTS):
        n += 1
        candidate = f"{stem}_{n}"
    return {part: folder / f"{candidate}_{part}.png" for part in PARTS}


def native_marker_scale(display_ratio: float) -> float:
    """Scale for markers drawn on the full-resolution frame so they keep the size they have on screen."""
    return max(1.0, 1.0 / display_ratio)
