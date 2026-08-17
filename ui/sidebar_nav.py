"""
sidebar_nav.py
Professional vertical navigation rail with icon buttons.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPushButton, QLabel, QStyle


class SidebarNav(QWidget):
    """Adobe-like side rail with grouped navigation actions."""

    sectionRequested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._buttons: dict[str, QPushButton] = {}
        self._build_ui()

    def _build_ui(self):
        self.setObjectName("sidebarNav")
        self.setFixedWidth(88)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 12, 10, 12)
        layout.setSpacing(10)

        brand = QLabel("DS")
        brand.setAlignment(Qt.AlignCenter)
        brand.setObjectName("sideBrand")
        brand.setFixedHeight(44)
        layout.addWidget(brand)

        self._add_btn(layout, "scan", "مسح", QStyle.SP_DialogOpenButton)
        self._add_btn(layout, "detect", "كشف", QStyle.SP_FileDialogContentsView)
        self._add_btn(layout, "crop", "قص", QStyle.SP_DesktopIcon)
        self._add_btn(layout, "enhance", "تحسين", QStyle.SP_DriveDVDIcon)
        self._add_btn(layout, "pages", "صفحات", QStyle.SP_FileDialogDetailedView)
        self._add_btn(layout, "export", "تصدير", QStyle.SP_DialogSaveButton)

        layout.addStretch(1)

    def _add_btn(self, layout, key: str, text: str, icon_enum):
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setObjectName("sideNavButton")
        btn.setIcon(self.style().standardIcon(icon_enum))
        btn.clicked.connect(lambda: self.sectionRequested.emit(key))
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(48)
        btn.setToolTip(text)
        layout.addWidget(btn)
        self._buttons[key] = btn

    def set_active(self, key: str):
        for k, btn in self._buttons.items():
            btn.setChecked(k == key)
