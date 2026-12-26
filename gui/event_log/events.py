from dataclasses import asdict, dataclass
from typing import ClassVar


@dataclass(kw_only=True)
class Event:
    """Base class for audit events. Subclasses set NAME and add payload fields."""

    NAME: ClassVar[str]
    source: str = 'user'

    def data(self) -> dict:
        d = asdict(self)
        d.pop('source', None)
        return d


@dataclass(kw_only=True)
class SessionStart(Event):
    NAME: ClassVar[str] = 'session_start'
    source: str = 'system'
    workspace: str
    activation: str
    continuity: str
    git: dict
    env: dict
    n_frames: int
    height: int
    width: int
    n_objects: int
    n_masks_existing: int
    n_click_frames_existing: int
    scale_factor: float


@dataclass(kw_only=True)
class SessionEnd(Event):
    NAME: ClassVar[str] = 'session_end'
    source: str = 'system'
    reason: str


@dataclass(kw_only=True)
class ModelActivated(Event):
    NAME: ClassVar[str] = 'model_activated'
    source: str = 'system'
    role: str
    descriptor: dict
    cause: str


@dataclass(kw_only=True)
class AppFocus(Event):
    NAME: ClassVar[str] = 'app_focus'
    active: bool


@dataclass(kw_only=True)
class MaskFirstSeen(Event):
    """Objects present in a mask loaded from disk that provenance cannot explain."""
    NAME: ClassVar[str] = 'mask_first_seen'
    source: str = 'auto'
    frame: int
    objs: list
