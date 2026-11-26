"""Inspector panel: filterable object list, active-object block and connections block."""
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QStyledItemDelegate, QVBoxLayout,
                               QWidget)

from gui.object_list import ObjectEntry, connection_action, filter_entries, row_text

_ID_ROLE = Qt.ItemDataRole.UserRole
_HINT_ROLE = Qt.ItemDataRole.UserRole + 1


def swatch_icon(rgb, size: int = 12) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(QColor(*rgb))
    return QIcon(pix)


class _HintDelegate(QStyledItemDelegate):
    """Draws a right-aligned hint (shortcut key, ⇄ marker) after the row text."""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        hint = index.data(_HINT_ROLE)
        if hint:
            painter.save()
            painter.setPen(option.palette.color(option.palette.ColorRole.PlaceholderText))
            painter.drawText(option.rect.adjusted(0, 0, -8, 0),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, hint)
            painter.restore()


def _section_title(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionTitle")
    return label


class ObjectPanel(QWidget):
    object_activated = Signal(int)
    connect_requested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self._entries: list[ObjectEntry] = []
        self._active = 0
        self._mode = 'annotation'

        header = QHBoxLayout()
        header.addWidget(_section_title("OBJECTS"))
        header.addStretch(1)
        self.count_label = QLabel()
        self.count_label.setObjectName("muted")
        header.addWidget(self.count_label)

        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter by id or class…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._render)

        self.list = QListWidget()
        self.list.setObjectName("objectList")
        self.list.setItemDelegate(_HintDelegate(self.list))
        self.list.setUniformItemSizes(True)
        self.list.itemClicked.connect(self._on_item_clicked)

        self.new_button = QPushButton("＋ New object")

        # Filled by GUI with the existing widgets (Class/Model family/DN, clear buttons…).
        self.props_box = QWidget()
        self.props_layout = QVBoxLayout(self.props_box)
        self.props_layout.setContentsMargins(0, 6, 0, 0)

        self.conn_box = QWidget()
        conn_layout = QVBoxLayout(self.conn_box)
        conn_layout.setContentsMargins(0, 6, 0, 0)
        conn_header = QHBoxLayout()
        self.conn_title = QLabel()
        self.conn_title.setObjectName("strong")
        self.conn_count = QLabel()
        self.conn_count.setObjectName("muted")
        conn_header.addWidget(self.conn_title)
        conn_header.addStretch(1)
        conn_header.addWidget(self.conn_count)
        conn_layout.addLayout(conn_header)
        conn_layout.addWidget(_section_title("CONNECTIONS"))
        self.chips_layout = QVBoxLayout()
        self.chips_layout.setSpacing(4)
        conn_layout.addLayout(self.chips_layout)
        # Filled by GUI with ＋ Pipe / ＋ None and Max connections.
        self.conn_actions_layout = QVBoxLayout()
        conn_layout.addLayout(self.conn_actions_layout)
        self.conn_box.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addLayout(header)
        layout.addWidget(self.filter_edit)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.new_button)
        layout.addWidget(self.props_box)
        layout.addWidget(self.conn_box)

    # ------------------------------------------------------------------ public
    def refresh(self, entries: list[ObjectEntry], active: int) -> None:
        self._entries = entries
        self._active = active
        self.count_label.setText(str(len(entries)))
        self._render()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        is_conn = mode == 'connection'
        self.conn_box.setVisible(is_conn)
        self.props_box.setVisible(not is_conn)
        self.new_button.setVisible(not is_conn)
        self._render()

    def set_connections(self, chips: list[tuple[str, Callable]], count_text: str,
                        title: str = "") -> None:
        while self.chips_layout.count():
            widget = self.chips_layout.takeAt(0).widget()
            if widget:
                widget.deleteLater()
        for text, on_remove in chips:
            chip = QPushButton(f"{text}   ×")
            chip.setProperty("chip", True)
            chip.setToolTip("Remove connection")
            chip.clicked.connect(on_remove)
            self.chips_layout.addWidget(chip)
        if not chips:
            empty = QLabel("No connections yet")
            empty.setObjectName("muted")
            self.chips_layout.addWidget(empty)
        self.conn_count.setText(count_text)
        self.conn_title.setText(title)

    # ----------------------------------------------------------------- private
    def _render(self) -> None:
        is_conn = self._mode == 'connection'
        self.list.blockSignals(True)
        self.list.clear()
        for e in filter_entries(self._entries, self.filter_edit.text()):
            item = QListWidgetItem(swatch_icon(e.color), row_text(e))
            item.setData(_ID_ROLE, e.obj_id)
            hints = []
            if is_conn and e.connected:
                hints.append("⇄")
            if e.obj_id <= 9:
                hints.append(str(e.obj_id))
            item.setData(_HINT_ROLE, "  ".join(hints))
            self.list.addItem(item)
            if e.obj_id == self._active:
                item.setSelected(True)
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        obj_id = item.data(_ID_ROLE)
        ctrl = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
        action = (connection_action(obj_id, self._active, ctrl)
                  if self._mode == 'connection' else "select")
        signal = {"select": self.object_activated, "connect": self.connect_requested}.get(action)

        def run():
            if signal is not None:
                signal.emit(obj_id)
            self._render()  # re-highlight the active object

        # Deferred: the handlers rebuild this list, which must not happen inside its own click signal.
        QTimer.singleShot(0, run)
