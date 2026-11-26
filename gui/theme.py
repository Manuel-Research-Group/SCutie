"""Light/dark theme tokens, the Qt stylesheet built from them, and theme persistence."""

_SHARED = {"danger": "#ef4444", "pos": "#16a34a", "neg": "#dc2626", "on_accent": "#ffffff"}
DEFAULT_THEME = "dark"

TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#16181d", "panel": "#1d2027", "line": "#2a2e37", "chip": "#262a33",
        "fg": "#d7dae0", "strong": "#ffffff", "accent": "#3b82f6", "accent_soft": "#2b3a55",
        "menu": "#22252d", "muted": "#8b919e", **_SHARED,
    },
    "light": {
        "bg": "#f6f7f9", "panel": "#ffffff", "line": "#e5e7eb", "chip": "#f1f3f6",
        "fg": "#1f2937", "strong": "#111111", "accent": "#4f46e5", "accent_soft": "#eef2ff",
        "menu": "#ffffff", "muted": "#6b7280", **_SHARED,
    },
}

_QSS = """
QWidget {{ background: {bg}; color: {fg}; font-size: 12px; }}
QWidget#panel, QFrame#panel {{ background: {panel}; border: 1px solid {line}; border-radius: 8px; }}
QLabel {{ background: transparent; }}
QLabel#hint, QLabel#muted {{ color: {muted}; }}
QLabel#sectionTitle {{ color: {muted}; font-size: 10px; font-weight: bold; letter-spacing: 1px; }}
QLabel#strong {{ color: {strong}; font-weight: bold; }}

QPushButton, QToolButton {{
    background: {chip}; color: {fg}; border: 1px solid {line}; border-radius: 6px;
    padding: 4px 10px; font-weight: bold;
}}
QPushButton:hover, QToolButton:hover {{ border-color: {accent}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {muted}; }}
QPushButton:checked, QToolButton:checked {{ background: {accent_soft}; border-color: {accent}; color: {strong}; }}
QPushButton[primary="true"] {{ background: {accent}; border-color: {accent}; color: {on_accent}; }}
QPushButton[danger="true"] {{ color: {danger}; }}
QPushButton[chip="true"] {{ font-weight: normal; padding: 2px 8px; }}

QWidget#segmented {{ background: {chip}; border: 1px solid {line}; border-radius: 7px; }}
QWidget#segmented QPushButton {{ background: transparent; border: none; padding: 4px 14px; }}
QWidget#segmented QPushButton:checked {{ background: {accent}; color: {on_accent}; border-radius: 6px; }}

QWidget#toolbar QToolButton {{ background: transparent; border: 1px solid transparent; padding: 6px; }}
QWidget#toolbar QToolButton:checked {{ background: {accent_soft}; border-color: {accent}; }}

QLineEdit, QSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {bg}; color: {fg}; border: 1px solid {line}; border-radius: 6px; padding: 3px 6px;
}}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border: 1px solid {accent}; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {menu}; selection-background-color: {accent_soft}; }}

QSlider::groove:horizontal {{ height: 5px; background: {line}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {on_accent}; border: 3px solid {accent}; width: 10px; height: 10px;
    margin: -6px 0; border-radius: 8px;
}}

QListWidget#objectList {{ background: {panel}; border: none; outline: none; }}
QListWidget#objectList::item {{ height: 24px; padding: 0 6px; border-radius: 5px; }}
QListWidget#objectList::item:hover {{ background: {chip}; }}
QListWidget {{ background: {panel}; border: 1px solid {line}; border-radius: 6px; }}
QListWidget::item:selected {{ background: {accent_soft}; color: {strong}; }}

QMenuBar {{ background: {panel}; border-bottom: 1px solid {line}; }}
QMenuBar::item {{ background: transparent; padding: 4px 10px; }}
QMenuBar::item:selected {{ background: {chip}; border-radius: 4px; }}
QMenu {{ background: {menu}; border: 1px solid {line}; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {accent_soft}; color: {strong}; }}
QMenu::item:disabled {{ color: {muted}; }}
QLabel#dangerItem {{ color: {danger}; background: transparent; padding: 5px 24px 5px 12px; border-radius: 4px; }}
QLabel#dangerItem:hover {{ background: {accent_soft}; }}
QLineEdit#frameField {{ font-weight: bold; }}
QLineEdit#frameField:focus {{ border: 2px solid {accent}; background: {accent_soft}; }}
QWidget#toolbar {{ background: {panel}; border: 1px solid {line}; border-radius: 8px; }}
QMenu::separator {{ height: 1px; background: {line}; margin: 4px 6px; }}

QProgressBar {{ background: {chip}; border: none; border-radius: 3px; max-height: 6px; text-align: center; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}

QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: {line}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: {menu}; color: {fg}; border: 1px solid {line}; }}
"""


def stylesheet(theme: str) -> str:
    if theme not in TOKENS:
        raise ValueError(f"Unknown theme: {theme!r}")
    return _QSS.format(**TOKENS[theme])


def _settings():
    # Imported lazily so this module (and its tests) stay importable without Qt.
    from PySide6.QtCore import QSettings
    return QSettings("SCutie", "gui")


def load_theme() -> str:
    value = _settings().value("theme", DEFAULT_THEME)
    return value if value in TOKENS else DEFAULT_THEME


def save_theme(theme: str) -> None:
    if theme not in TOKENS:
        raise ValueError(f"Unknown theme: {theme!r}")
    _settings().setValue("theme", theme)
