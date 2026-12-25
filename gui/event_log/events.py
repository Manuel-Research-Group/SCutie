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
