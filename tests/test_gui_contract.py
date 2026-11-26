"""Every `self.gui.<name>` the controller touches must still be defined in GUI."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IGNORED = {"show", "showMaximized"}  # inherited from QWidget


def test_every_controller_gui_attribute_is_defined():
    controller_src = (ROOT / "gui" / "main_controller.py").read_text(encoding="utf-8")
    gui_src = (ROOT / "gui" / "gui.py").read_text(encoding="utf-8")

    names = set(re.findall(r"self\.gui\.([A-Za-z_]\w*)", controller_src)) - IGNORED
    missing = sorted(
        name for name in names
        if not re.search(rf"self\.{name}\s*[,=]|def {name}\(", gui_src)
    )
    assert not missing, f"GUI is missing attributes used by the controller: {missing}"
