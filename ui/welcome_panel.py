from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton,
                              QHBoxLayout, QSplitter)


class WelcomePanel(QWidget):
    """Landing panel shown before loading any document."""

    openRequested    = pyqtSignal()
    addPageRequested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    # ── build ─────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.setObjectName("welcomePanel")

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(0)

        # ── Thin app-name header ──────────────────────────────────────────
        header = QLabel("ماسح المستندات")
        header.setObjectName("welcomeTitle")
        header.setAlignment(Qt.AlignCenter)
        header.setFixedHeight(46)
        root.addWidget(header)

        # ── Full-area splitter ────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)
        splitter.setChildrenCollapsible(False)
        splitter.setObjectName("welcomeSplitter")
        splitter.setStyleSheet("""
            QSplitter::handle { background: #313244; }
        """)

        # ── Pane 1 : فتح صورة ─────────────────────────────────────────────
        pane1 = QWidget()
        pane1.setObjectName("welcomePane1")
        pane1.setStyleSheet("""
            QWidget#welcomePane1 {
                background: #1e1e2e;
                border: 1px solid #313244;
                border-radius: 10px;
            }
        """)
        p1_layout = QVBoxLayout(pane1)
        p1_layout.setContentsMargins(40, 40, 40, 40)
        p1_layout.setSpacing(18)
        p1_layout.setAlignment(Qt.AlignCenter)

        pane1_title = QLabel("المساحة 1")
        pane1_title.setAlignment(Qt.AlignCenter)
        pane1_title.setStyleSheet(
            "color: #6c7086; font-size: 13px; letter-spacing: 2px; font-weight: bold;"
        )

        subtitle1 = QLabel(
            "ماسح مستندات سطح المكتب مع كشف تلقائي للحواف،\n"
            "قص يدوي، فلاتر تحسين، وتصدير PDF."
        )
        subtitle1.setObjectName("welcomeSubtitle")
        subtitle1.setAlignment(Qt.AlignCenter)

        btn_open = QPushButton("فتح صورة")
        btn_open.setObjectName("welcomePrimaryButton")
        btn_open.setCursor(Qt.PointingHandCursor)
        btn_open.setFixedWidth(200)
        btn_open.clicked.connect(self.openRequested.emit)

        subtitle2 = QLabel(
            "ماسح مستندات سطح المكتب مع كشف تلقائي للحواف،\n"
            "قص يدوي، فلاتر تحسين، وتصدير PDF."
        )
        subtitle2.setObjectName("welcomeSubtitle")
        subtitle2.setAlignment(Qt.AlignCenter)

        btn_add = QPushButton("إضافة صفحة")
        btn_add.setObjectName("welcomeSecondaryButton")
        btn_add.setCursor(Qt.PointingHandCursor)
        btn_add.setFixedWidth(200)
        btn_add.clicked.connect(self.addPageRequested.emit)

        p1_layout.addWidget(pane1_title)
        p1_layout.addWidget(subtitle1)
        p1_layout.addWidget(subtitle2)
        p1_layout.addWidget(btn_open, 0, Qt.AlignCenter)
        p1_layout.addWidget(btn_add, 0, Qt.AlignCenter)

        # ── Pane 2 : فارغة ────────────────────────────────────────────────
        pane2 = QWidget()
        pane2.setObjectName("welcomePane2")
        pane2.setStyleSheet("""
            QWidget#welcomePane2 {
                background: #1e1e2e;
                border: 1px solid #313244;
                border-radius: 10px;
            }
        """)
        p2_layout = QVBoxLayout(pane2)
        p2_layout.setContentsMargins(40, 40, 40, 40)
        p2_layout.setSpacing(18)
        p2_layout.setAlignment(Qt.AlignCenter)

        pane2_title = QLabel("المساحة 2")
        pane2_title.setAlignment(Qt.AlignCenter)
        pane2_title.setStyleSheet(
            "color: #6c7086; font-size: 13px; letter-spacing: 2px; font-weight: bold;"
        )
        p2_layout.addWidget(pane2_title)

        splitter.addWidget(pane1)
        splitter.addWidget(pane2)
        splitter.setSizes([1, 1])
        root.addWidget(splitter, 1)

        # ── Bottom tips bar ───────────────────────────────────────────────
        tips = QLabel(
            "تلميحات: Ctrl+O لفتح صورة،  Ctrl+E لتصدير PDF،  Esc للخروج من وضع القص."
        )
        tips.setObjectName("welcomeTips")
        tips.setAlignment(Qt.AlignCenter)
        tips.setFixedHeight(28)
        root.addWidget(tips)
