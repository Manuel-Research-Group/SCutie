"""Environment settings dialog: side tabs (QListWidget) driving a QStackedWidget of pages."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QListWidget, QStackedWidget, QWidget


class SettingsDialog(QDialog):

    def __init__(self, parent, pages: list[tuple[str, QWidget]]):
        super().__init__(parent)
        self.setWindowTitle("Environment settings")
        self.setMinimumSize(560, 360)

        self.tabs = QListWidget()
        self.tabs.setFixedWidth(160)
        self.stack = QStackedWidget()
        for name, page in pages:
            self.tabs.addItem(name)
            self.stack.addWidget(page)
        self.tabs.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.tabs.setCurrentRow(0)

        layout = QHBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(self.stack, 1)

    def show_page(self, name: str) -> None:
        matches = self.tabs.findItems(name, Qt.MatchFlag.MatchExactly)
        if matches:
            self.tabs.setCurrentItem(matches[0])
        self.show()
        self.raise_()
        self.activateWindow()
