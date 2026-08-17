"""
page_panel.py
Thumbnail sidebar showing all loaded pages.  Supports:
  - Thumbnail list with page numbers
  - Select / remove pages
  - Reorder via drag-and-drop
"""

from __future__ import annotations
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QListWidget,
                              QListWidgetItem, QLabel, QPushButton, QAbstractItemView,
                              QSizePolicy, QStyle)
from PyQt5.QtGui  import QPixmap, QIcon, QImage
from PyQt5.QtCore import Qt, pyqtSignal, QSize
from PIL import Image


THUMB_SIZE = 90   # px thumbnail square


def _pil_thumb(pil_img: Image.Image) -> QPixmap:
    """Create a square QPixmap thumbnail."""
    img = pil_img.copy()
    img.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
    rgb  = img.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    # Deep-copy pixel buffer to avoid dangling memory from temporary bytes.
    qimg = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class PagePanel(QWidget):
    """
    Sidebar widget.

    Signals
    -------
    pageSelected(int)   – user clicked page at *index*
    pageDeleted(int)    – user deleted page at *index*
    """

    pageSelected = pyqtSignal(int)
    pageDeleted  = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pages: list[Image.Image] = []
        self._build_ui()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_page(self, pil_img: Image.Image):
        self._pages.append(pil_img)
        self._refresh()

    def replace_page(self, index: int, pil_img: Image.Image):
        if 0 <= index < len(self._pages):
            self._pages[index] = pil_img
            self._refresh()

    def remove_page(self, index: int):
        if 0 <= index < len(self._pages):
            self._pages.pop(index)
            self._refresh()

    def get_pages(self) -> list[Image.Image]:
        return list(self._pages)

    def page_count(self) -> int:
        return len(self._pages)

    def current_index(self) -> int:
        return self._list.currentRow()

    def select(self, index: int):
        self._list.setCurrentRow(index)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Header
        header = QLabel("الصفحات")
        header.setStyleSheet("color: #cdd6f4; font-weight: bold; font-size: 13px;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        # Thumbnail list
        self._list = QListWidget()
        self._list.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self._list.setDragDropMode(QAbstractItemView.InternalMove)
        self._list.setSpacing(4)
        self._list.setStyleSheet("""
            QListWidget {
                background: #181825;
                border: 1px solid #313244;
                border-radius: 6px;
                color: #cdd6f4;
            }
            QListWidget::item:selected {
                background: #45475a;
            }
            QListWidget::item:hover {
                background: #313244;
            }
        """)
        self._list.currentRowChanged.connect(self._on_row_changed)
        self._list.model().rowsMoved.connect(self._on_rows_moved)
        layout.addWidget(self._list, 1)

        # Delete button
        btn_del = QPushButton("حذف")
        btn_del.setIcon(self.style().standardIcon(QStyle.SP_TrashIcon))
        btn_del.setStyleSheet("""
            QPushButton {
                background: #c0392b; color: #f7f8fa;
                border: none; border-radius: 6px;
                padding: 6px; font-weight: 600;
            }
            QPushButton:hover { background: #e74c3c; }
        """)
        btn_del.clicked.connect(self._on_delete)
        layout.addWidget(btn_del)

        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.setFixedWidth(THUMB_SIZE + 40)

    def _refresh(self):
        current = self._list.currentRow()
        self._list.clear()
        for idx, img in enumerate(self._pages):
            icon = QIcon(_pil_thumb(img))
            item = QListWidgetItem(icon, f" {idx + 1}")
            item.setSizeHint(QSize(THUMB_SIZE + 20, THUMB_SIZE + 20))
            item.setData(Qt.UserRole, idx)   # store original index for reorder
            self._list.addItem(item)
        # Restore selection
        if self._pages:
            row = min(current, len(self._pages) - 1)
            self._list.setCurrentRow(max(0, row))

    def _on_row_changed(self, row: int):
        if row >= 0:
            self.pageSelected.emit(row)

    def _on_rows_moved(self, *_):
        """Sync internal list order after drag-reorder.
        
        After Qt moves the rows the item text labels are stale (they
        still reflect the *old* position numbers).  We rebuild the page
        list by taking a snapshot of item user-data (set via setData)
        rather than parsing the label text.
        """
        # Re-number items and reorder internal list by current visual order
        # Use item data stored as Qt.UserRole (original index at last refresh)
        new_pages = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            orig_idx = item.data(Qt.UserRole)
            if orig_idx is not None and 0 <= orig_idx < len(self._pages):
                new_pages.append(self._pages[orig_idx])
        if len(new_pages) == len(self._pages):
            self._pages = new_pages
        self._refresh()

    def _on_delete(self):
        row = self._list.currentRow()
        if row >= 0:
            self.pageDeleted.emit(row)
