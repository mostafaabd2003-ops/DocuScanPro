"""
main_window.py
Main application window for DocuScan Pro.

Layout
------
  ┌─ MenuBar ──────────────────────────────────────────┐
  ├─ ToolBar ──────────────────────────────────────────┤
  ├─ Body ─────────────────────────────────────────────┤
  │  ┌─ PagePanel ──┬─ Left viewer ─┬─ Right viewer ─┐ │
  │  │  (sidebar)   │  (original)   │  (processed)   │ │
  │  └──────────────┴───────────────┴────────────────┘ │
  ├─ StatusBar ─────────────────────────────────────────┤
  └─────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from PyQt5.QtCore  import Qt, QThread, pyqtSignal, QObject, QTimer
from PyQt5.QtGui   import QIcon, QKeySequence, QPainter, QCursor
from PyQt5.QtPrintSupport import QPrinter, QPrintDialog
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QSplitter, QVBoxLayout, QHBoxLayout,
    QToolBar, QAction, QFileDialog, QMessageBox, QLabel,
    QComboBox, QStatusBar, QApplication, QProgressBar, QStackedWidget,
    QInputDialog,
    QShortcut, QFrame, QStyle
)

from ui.image_viewer import ImageViewer, pil_to_qpixmap
from ui.page_panel   import PagePanel
from ui.welcome_panel import WelcomePanel
from modules.image_processing import (
    warp_perspective, warp_perspective_to_a4, enhance_image, resize_for_preview
)
from modules.id_ai import process_id_image
from modules.id_card_detector import detect_id_card, detect_id_cards
from modules.pdf_export   import export_pdf, reportlab_available


# Canvas A4 pages are built at 200 DPI (1654 × 2339 px); match printer DPI to avoid
# upscaling to 600+ DPI which makes Qt's smooth scale very slow.
A4_PRINT_DPI = 200

# ─────────────────────────────────────────────────────────────────────────────
# Background worker (keeps UI responsive during heavy processing)
# ─────────────────────────────────────────────────────────────────────────────

class Worker(QThread):
    finished = pyqtSignal(object)   # result payload
    error    = pyqtSignal(str)

    def __init__(self, fn, *args):
        super().__init__()
        self._fn   = fn
        self._args = args

    def run(self):
        try:
            result = self._fn(*self._args)
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# MainWindow
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):

    MAX_UNDO = 20   # undo history depth

    def __init__(self):
        super().__init__()
        self.setWindowTitle("ماسح المستندات")
        self.setLayoutDirection(Qt.RightToLeft)
        self.setAcceptDrops(True)
        # Keep minimum size modest so high-DPI/small displays can show the window.
        self.setMinimumSize(520, 360)
        self.resize(1100, 760)

        # ── State ──────────────────────────────────────────────────────────
        self._full_res_img: Image.Image | None = None   # full resolution original
        self._orig_img    : Image.Image | None = None   # display version
        self._proc_img    : Image.Image | None = None
        self._corners     : list | None        = None   # 4-point quad

        self._undo_stack  : list[Image.Image]  = []
        self._redo_stack  : list[Image.Image]  = []

        self._worker_thread: QThread | None    = None   # background thread slot
        self._id_slots: list[tuple[int, int, int, int]] = []
        self._next_id_slot_idx: int = 0
        self._selected_id_slot_idx: int | None = None
        self._hover_id_slot_idx: int | None = None
        self._move_source_slot_idx: int | None = None
        self._filled_id_slots: set[int] = set()
        self._id_canvas_img: Image.Image | None = None
        self._a4_sheet_mode: str | None = None  # None | "id" | "photos" | "general"
        self._suspend_page_selected: bool = False
        self._pending_slot_source: Image.Image | None = None
        self._source_images: list[Image.Image] = []
        self._current_source_idx: int = -1

        # ── UI ─────────────────────────────────────────────────────────────
        self._build_menu()
        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        self._bind_shortcuts()

        self._place_id_on_a4(seed_from_current=False, add_new_page=False)
        self._status("جاهز  –  صفحة الهوية مفتوحة.", 0)

    # ── Build UI ──────────────────────────────────────────────────────────

    def _build_menu(self):
        mb = self.menuBar()

        # File
        fm = mb.addMenu("&ملف")
        self._add_action(fm, "فتح صورة…",    self._open_image,      "Ctrl+O")
        self._add_action(fm, "إضافة صفحة…",      self._add_page_action, "Ctrl+Shift+O")
        fm.addSeparator()
        self._add_action(fm, "حفظ الصورة…",    self._save_image,      "Ctrl+S")
        self._add_action(fm, "الصفحة العامة A4…", self._place_general_a4)
        self._add_action(fm, "صفحة الصور A4…", self._place_photos_on_a4)
        self._add_action(fm, "طباعة ورقة A4…", self._print_a4_page,   "Ctrl+P")
        self._add_action(fm, "تصدير PDF…",    self._export_pdf,      "Ctrl+E")
        fm.addSeparator()
        self._add_action(fm, "خروج",           self.close,            "Ctrl+Q")

        # Edit
        em = mb.addMenu("&تحرير")
        self._add_action(em, "تراجع",  self._undo, "Ctrl+Z")
        self._add_action(em, "إعادة",  self._redo, "Ctrl+Y")
        em.addSeparator()
        self._add_action(em, "تدوير يمين", self._rotate_right, "Ctrl+R")
        self._add_action(em, "تدوير يسار", self._rotate_left, "Ctrl+Shift+R")
        em.addSeparator()
        self._add_action(em, "إعادة للأصل", self._reset_to_original)

        # View
        vm = mb.addMenu("&عرض")
        self._add_action(vm, "ملاءمة العرض (كلا اللوحتين)", self._fit_views)

        # Help
        hm = mb.addMenu("&مساعدة")
        self._add_action(hm, "حول ماسح المستندات", self._show_about)

    def _build_toolbar(self):
        tb = QToolBar("شريط الأدوات")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        tb.setIconSize(tb.iconSize() * 1.2)
        self.addToolBar(tb)

        # ── Actions ────────────────────────────────────────────────────────
        self._act_open   = self._tb_action(tb, "فتح",       self._open_image,      "تحميل صورة من ملف", self.style().standardIcon(QStyle.SP_DialogOpenButton))
        tb.addSeparator()
        self._act_ai_crop = self._tb_action(tb, "قص ذكي", self._ai_process_current, "تحسين وقص بالذكاء الاصطناعي", self.style().standardIcon(QStyle.SP_ComputerIcon))
        self._act_detect = self._tb_action(tb, "كشف تلقائي", self._auto_detect,    "كشف حواف المستند تلقائياً", self.style().standardIcon(QStyle.SP_FileDialogContentsView))
        self._act_crop   = self._tb_action(tb, "قص يدوي", self._toggle_crop_mode, "انقر 4 زوايا للقص يدوياً", self.style().standardIcon(QStyle.SP_DesktopIcon))
        self._act_crop.setCheckable(True)
        self._act_apply  = self._tb_action(tb, "تطبيق القص", self._apply_crop, "تطبيق تحديد الزوايا الحالي", self.style().standardIcon(QStyle.SP_DialogApplyButton))
        self._act_rot_r  = self._tb_action(tb, "تدوير يمين", self._rotate_right, "تدوير الصورة 90 درجة مع عقارب الساعة (Ctrl+R)", self.style().standardIcon(QStyle.SP_ArrowRight))
        self._act_rot_l  = self._tb_action(tb, "تدوير يسار", self._rotate_left, "تدوير الصورة 90 درجة عكس عقارب الساعة (Ctrl+Shift+R)", self.style().standardIcon(QStyle.SP_ArrowLeft))
        self._act_prev_source = self._tb_action(tb, "السابق", self._prev_source_image, "الصورة السابقة في المساحة 1 (Alt+Left)", self.style().standardIcon(QStyle.SP_ArrowBack))
        self._act_next_source = self._tb_action(tb, "التالي", self._next_source_image, "الصورة التالية في المساحة 1 (Alt+Right)", self.style().standardIcon(QStyle.SP_ArrowForward))
        tb.addSeparator()

        # Enhancement filter combobox inside toolbar
        lbl = QLabel("  الفلتر: ")
        lbl.setStyleSheet("color:#cdd6f4; font-size:12px;")
        tb.addWidget(lbl)

        self._filter_combo = QComboBox()
        self._filter_combo.addItems(["الأصلي", "رمادي", "أبيض وأسود", "تباين عالي", "حدّة"])
        self._filter_combo.setToolTip("اختر فلتر التحسين")
        self._filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        tb.addWidget(self._filter_combo)

        tb.addSeparator()
        self._act_save   = self._tb_action(tb, "حفظ",        self._save_image,     "حفظ الصورة المعالجة", self.style().standardIcon(QStyle.SP_DialogSaveButton))
        self._act_print  = self._tb_action(tb, "طباعة A4",   self._print_a4_page,  "طباعة ورقة الهوية A4 (Ctrl+P)", self.style().standardIcon(QStyle.SP_DialogSaveButton))
        self._act_pdf    = self._tb_action(tb, "تصدير PDF",  self._export_pdf,     "تصدير كل الصفحات إلى PDF", self.style().standardIcon(QStyle.SP_DialogSaveButton))
        tb.addSeparator()

        self._act_id_a4 = self._tb_action(tb, "الهوية", self._place_id_on_a4, "وضع الصورة على ورقة A4", self.style().standardIcon(QStyle.SP_FileIcon))
        self._act_general_a4 = self._tb_action(tb, "الصفحة العامة", self._place_general_a4, "إنشاء ورقة A4 عامة", self.style().standardIcon(QStyle.SP_DirHomeIcon))
        self._act_photos_a4 = self._tb_action(tb, "الصور", self._place_photos_on_a4, "وضع الصور على ورقة A4", self.style().standardIcon(QStyle.SP_DirIcon))
        self._update_source_nav_actions()

    def _build_body(self):
        central = QWidget()
        self.setCentralWidget(central)
        h_layout = QHBoxLayout(central)
        h_layout.setContentsMargins(6, 6, 6, 6)
        h_layout.setSpacing(6)

        # ── Page panel (sidebar) ───────────────────────────────────────────
        self._page_panel = PagePanel()
        self._page_panel.pageSelected.connect(self._on_page_selected)
        self._page_panel.pageDeleted.connect(self._on_page_deleted)
        h_layout.addWidget(self._page_panel)

        self._workspace_stack = QStackedWidget()

        self._welcome_panel = WelcomePanel()
        self._welcome_panel.openRequested.connect(self._open_image)
        self._welcome_panel.addPageRequested.connect(self._add_page_action)
        self._workspace_stack.addWidget(self._welcome_panel)

        # ── Viewer splitter ────────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)

        # Left: original
        left_frame = self._viewer_frame("الصورة الأصلية")
        self._left_viewer = ImageViewer(label_text="اسحب صورة هنا\nأو استخدم فتح")
        self._left_viewer.setAcceptDrops(True)
        self._left_viewer.dragEnterEvent  = self._drag_enter
        self._left_viewer.dropEvent       = self._drop_event
        self._left_viewer.cornersChanged.connect(self._on_corners_changed)
        left_frame.layout().addWidget(self._left_viewer)

        # Right: processed
        right_frame = self._viewer_frame("الصورة المعالجة")
        self._right_viewer = ImageViewer(label_text="النتيجة المعالجة\nستظهر هنا")
        self._right_viewer.setAcceptDrops(True)
        self._right_viewer.dragEnterEvent = self._drag_enter
        self._right_viewer.dropEvent = self._drop_event
        self._right_viewer.setMouseTracking(True)
        self._right_viewer_base_mouse_press = self._right_viewer.mousePressEvent
        self._right_viewer_base_mouse_move = self._right_viewer.mouseMoveEvent
        self._right_viewer_base_leave = self._right_viewer.leaveEvent
        self._right_viewer.mousePressEvent = self._on_right_viewer_mouse_press
        self._right_viewer.mouseMoveEvent = self._on_right_viewer_mouse_move
        self._right_viewer.leaveEvent = self._on_right_viewer_leave
        right_frame.layout().addWidget(self._right_viewer)

        splitter.addWidget(left_frame)
        splitter.addWidget(right_frame)
        splitter.setSizes([600, 600])

        self._workspace_stack.addWidget(splitter)
        self._workspace_stack.setCurrentIndex(0)

        h_layout.addWidget(self._workspace_stack, 1)

    def _build_statusbar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)

        self._status_label = QLabel("جاهز")
        self._status_label.setStyleSheet("color: #a6adc8;")
        sb.addWidget(self._status_label, 1)

        self._progress = QProgressBar()
        self._progress.setMaximumSize(200, 16)
        self._progress.setRange(0, 0)         # indeterminate
        self._progress.setVisible(False)
        sb.addPermanentWidget(self._progress)

        self._info_label = QLabel()
        self._info_label.setStyleSheet("color: #6c7086; margin-right: 8px;")
        sb.addPermanentWidget(self._info_label)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+Z"), self, self._undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self._redo)
        QShortcut(QKeySequence("Ctrl+O"), self, self._open_image)
        QShortcut(QKeySequence("Ctrl+S"), self, self._save_image)
        QShortcut(QKeySequence("Ctrl+E"), self, self._export_pdf)
        QShortcut(QKeySequence("Ctrl+R"), self, self._rotate_right)
        QShortcut(QKeySequence("Ctrl+Shift+R"), self, self._rotate_left)
        QShortcut(QKeySequence("Escape"), self, self._cancel_crop_mode)
        QShortcut(QKeySequence("Alt+Left"), self, self._prev_source_image)
        QShortcut(QKeySequence("Alt+Right"), self, self._next_source_image)


    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _viewer_frame(title: str) -> QFrame:
        frame = QFrame()
        frame.setStyleSheet("QFrame { background:#181825; border-radius:10px; }")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        lbl = QLabel(title)
        lbl.setStyleSheet("color:#a6adc8; font-size:11px; font-weight:bold;"
                          "letter-spacing:1px; padding:2px 4px;")
        layout.addWidget(lbl)
        return frame

    @staticmethod
    def _add_action(menu, text, slot, shortcut=None):
        act = menu.addAction(text)
        act.triggered.connect(slot)
        if shortcut:
            act.setShortcut(shortcut)
        return act

    @staticmethod
    def _tb_action(toolbar, text, slot, tooltip="", icon: QIcon | None = None) -> QAction:
        act = QAction(text, toolbar)
        if icon is not None:
            act.setIcon(icon)
        act.setToolTip(tooltip)
        act.triggered.connect(slot)
        toolbar.addAction(act)
        return act

    def _status(self, msg: str, timeout: int = 4000):
        self._status_label.setText(msg)

    def _show_workspace(self, has_image: bool):
        self._workspace_stack.setCurrentIndex(1 if has_image else 0)

    def _set_busy(self, busy: bool):
        self._progress.setVisible(busy)
        self.setEnabled(not busy)

    def _update_info(self):
        if self._orig_img:
            w, h = self._orig_img.size
            self._info_label.setText(f"{w} × {h} بكسل  |  الصفحات: {self._page_panel.page_count()}")
        else:
            self._info_label.setText("")

    def _push_undo(self, img: Image.Image):
        """Push current processed image onto undo stack."""
        if img is not None:
            self._undo_stack.append(img.copy())
            if len(self._undo_stack) > self.MAX_UNDO:
                self._undo_stack.pop(0)
            self._redo_stack.clear()

    def _clear_source_gallery(self):
        self._source_images = []
        self._current_source_idx = -1
        self._update_source_nav_actions()

    def _append_source_image(self, image: Image.Image, select: bool = True):
        if image is None:
            return
        self._source_images.append(image.convert("RGB").copy())
        if self._current_source_idx < 0 or select:
            self._current_source_idx = len(self._source_images) - 1
            self._show_source_image_by_index(self._current_source_idx)
        else:
            self._update_source_nav_actions()

    def _sync_current_source_from_view(self):
        if 0 <= self._current_source_idx < len(self._source_images) and self._full_res_img is not None:
            self._source_images[self._current_source_idx] = self._full_res_img.convert("RGB").copy()

    def _show_source_image_by_index(self, index: int):
        if not (0 <= index < len(self._source_images)):
            return
        full_img = self._source_images[index].convert("RGB").copy()
        display_img = resize_for_preview(full_img, max_side=4000)
        self._current_source_idx = index
        self._full_res_img = full_img
        self._orig_img = display_img
        self._corners = None
        self._cancel_crop_mode()
        self._left_viewer.set_image(display_img.copy())
        self._update_info()
        self._update_source_nav_actions()

    def _update_source_nav_actions(self):
        if not hasattr(self, "_act_prev_source") or not hasattr(self, "_act_next_source"):
            return
        has_many = len(self._source_images) > 1
        prev_enabled = has_many and self._current_source_idx > 0
        next_enabled = has_many and self._current_source_idx < (len(self._source_images) - 1)
        self._act_prev_source.setEnabled(prev_enabled)
        self._act_next_source.setEnabled(next_enabled)

    def _prev_source_image(self):
        if len(self._source_images) <= 1:
            return
        if self._current_source_idx <= 0:
            self._status("ℹ  هذه أول صورة في المساحة 1.")
            self._update_source_nav_actions()
            return
        self._sync_current_source_from_view()
        self._show_source_image_by_index(self._current_source_idx - 1)
        self._status(f"🖼  الصورة {self._current_source_idx + 1} من {len(self._source_images)} في المساحة 1.")

    def _next_source_image(self):
        if len(self._source_images) <= 1:
            return
        if self._current_source_idx >= len(self._source_images) - 1:
            self._status("ℹ  هذه آخر صورة في المساحة 1.")
            self._update_source_nav_actions()
            return
        self._sync_current_source_from_view()
        self._show_source_image_by_index(self._current_source_idx + 1)
        self._status(f"🖼  الصورة {self._current_source_idx + 1} من {len(self._source_images)} في المساحة 1.")

    # ── Image loading ─────────────────────────────────────────────────────

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "فتح صورة", "",
            "الصور (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;كل الملفات (*)"
        )
        if path:
            self._load_file(path)

    def _load_file(self, path: str):
        try:
            img = Image.open(path).convert("RGB")
            self._full_res_img = img  # keep full resolution
            # Only resize for display if very large
            display_img = resize_for_preview(img, max_side=4000)
        except Exception as exc:
            QMessageBox.warning(self, "خطأ في الفتح", f"تعذر فتح الصورة:\n{exc}")
            return

        self._orig_img  = display_img
        self._proc_img  = display_img.copy()
        self._corners   = None
        self._id_slots = []
        self._next_id_slot_idx = 0
        self._selected_id_slot_idx = None
        self._hover_id_slot_idx = None
        self._move_source_slot_idx = None
        self._filled_id_slots.clear()
        self._id_canvas_img = None
        self._a4_sheet_mode = None
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._clear_source_gallery()
        self._append_source_image(self._full_res_img, select=True)

        self._left_viewer.set_image(img)
        self._right_viewer.set_image(img.copy())
        self._show_workspace(True)
        self._cancel_crop_mode()
        self._filter_combo.setCurrentIndex(0)
        self._update_info()
        self._status(f"تم التحميل: {Path(path).name}")

        # Delay auto-detect until the UI event cycle is stable after file load.
        QTimer.singleShot(0, self._auto_detect)

    def _add_page_action(self):
        """Add another image as a new page (without replacing the current one)."""
        if self._proc_img is None:
            QMessageBox.information(self, "لا توجد صورة", "حمّل صورة أولاً.")
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "إضافة صفحة", "",
            "الصور (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;كل الملفات (*)"
        )
        if path:
            self._load_as_new_page(path)

    def _load_as_new_page(self, path: str):
        """Load an image into a new page slot without overwriting existing pages."""
        self._commit_current_to_pages()
        # Add a placeholder slot and pre-select it so the next commit writes there.
        self._suspend_page_selected = True
        try:
            self._page_panel.add_page(Image.new("RGB", (8, 8)))
            self._page_panel.select(self._page_panel.page_count() - 1)
        finally:
            self._suspend_page_selected = False
        self._load_file(path)

    def _create_new_page_slot(self):
        """Reserve a new page entry so generated output doesn't replace the current page."""
        self._commit_current_to_pages()
        self._suspend_page_selected = True
        try:
            self._page_panel.add_page(Image.new("RGB", (8, 8)))
            self._page_panel.select(self._page_panel.page_count() - 1)
        finally:
            self._suspend_page_selected = False

    def _commit_current_to_pages(self):
        """Save the current processed image into the page panel."""
        if self._proc_img is None:
            return
        self._suspend_page_selected = True
        try:
            # Avoid duplicates
            if self._page_panel.page_count() == 0:
                self._page_panel.add_page(self._proc_img.copy())
            else:
                idx = self._page_panel.current_index()
                if idx < 0:
                    idx = 0
                self._page_panel.replace_page(idx, self._proc_img.copy())
                self._page_panel.select(idx)
        finally:
            self._suspend_page_selected = False

    # ── Document detection ─────────────────────────────────────────────────

    def _auto_detect(self):
        if self._orig_img is None:
            self._status("⚠  لم يتم تحميل صورة.")
            return

        self._status("جاري كشف المستند…")
        self._set_busy(True)
        self._run_worker(self._detect_document_pipeline, (self._orig_img,), self._on_detect_done)

    def _detect_document_pipeline(self, pil_img: Image.Image):
        """Run the standalone ID-card detector and adapt output to current UI contract."""
        cv_img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        result = detect_id_card(
            cv_img,
            max_detect_side=1400,
            aspect_range=(1.30, 1.80),
        )
        if not result.found or result.corners_original is None:
            return None, pil_img

        preview = pil_img
        if result.preview_image is not None:
            preview_rgb = cv2.cvtColor(result.preview_image, cv2.COLOR_BGR2RGB)
            preview = Image.fromarray(preview_rgb)

        corners = np.array(result.corners_original, dtype="float32")
        return corners, preview

    def _on_detect_done(self, result):
        self._set_busy(False)
        corners, debug_img = result
        if corners is None:
            self._enter_manual_crop_mode("⚠  لم يتم الكشف عن مستند. افتُح القص اليدوي وحدد 4 زوايا.")
            return

        self._corners = corners
        # Keep the full-res original in the left viewer, just overlay corners
        self._left_viewer.set_corners(
            [(float(c[0]), float(c[1])) for c in corners]
        )
        self._status("✅  تم الكشف عن المستند في المساحة 1. اضغط تطبيق القص للقص في المساحة 1 فقط.")

    # ── AI ID/document processing ──────────────────────────────────────────

    def _ai_process_current(self):
        if self._full_res_img is None and self._orig_img is None:
            QMessageBox.warning(self, "لا توجد صورة", "حمّل صورة أولاً.")
            return

        source_img = self._full_res_img if self._full_res_img is not None else self._orig_img
        self._status("جاري التعرف على الهوية...")
        self._set_busy(True)
        self._run_worker(self._ai_process_pipeline, (source_img.copy(),), self._on_ai_process_done, error_prefix="فشل القص الذكي")

    def _ai_process_pipeline(self, pil_img: Image.Image):
        cv_img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        return process_id_image(cv_img)

    def _on_ai_process_done(self, result):
        self._set_busy(False)
        if not result.get("success") or result.get("image") is None:
            self._status("لم يتم العثور على هوية بشكل واضح")
            error = result.get("error") or "No valid ID detected"
            QMessageBox.information(self, "القص الذكي", f"لم يتم العثور على هوية بشكل واضح.\n{error}")
            return

        output_rgb = cv2.cvtColor(result["image"], cv2.COLOR_BGR2RGB)
        processed = Image.fromarray(output_rgb).convert("RGB")
        self._push_undo(self._proc_img)
        self._proc_img = processed
        self._right_viewer.set_image(processed)
        self._commit_current_to_pages()
        self._status("تم التعرف على الهوية وقصها بنجاح")

    # ── Manual crop ────────────────────────────────────────────────────────

    def _enter_manual_crop_mode(self, message: str | None = None):
        if self._orig_img is None:
            return
        self._act_crop.setChecked(True)
        self._left_viewer.set_crop_mode(True)
        self._left_viewer.set_image(self._orig_img)
        if message is None:
            message = "القص اليدوي: انقر 4 زوايا على الصورة اليسرى ثم اضغط تطبيق القص."
        self._status(message)

    def _toggle_crop_mode(self):
        mode = self._act_crop.isChecked()
        if mode:
            self._enter_manual_crop_mode()
        else:
            self._cancel_crop_mode(status_msg="تم إلغاء وضع القص اليدوي.")

    def _cancel_crop_mode(self, status_msg: str | None = None):
        if hasattr(self, "_act_crop"):
            self._act_crop.setChecked(False)
        self._left_viewer.set_crop_mode(False)
        if status_msg:
            self._status(status_msg)

    def _on_corners_changed(self, corners: list):
        self._corners = [(c[0], c[1]) for c in corners]
        if len(corners) == 4:
            self._status("✅  تم تحديد 4 زوايا. انقر تطبيق القص للمتابعة.")

    def _apply_crop(self):
        if self._orig_img is None:
            QMessageBox.warning(self, "لا توجد صورة", "حمّل صورة أولاً.")
            return
        corners = self._left_viewer.get_corners()
        if len(corners) != 4:
            QMessageBox.warning(self, "تحديد غير مكتمل",
                                "يرجى النقر على 4 زوايا بالضبط في الصورة اليسرى.")
            return
        self._apply_crop_with_corners(np.array(corners, dtype="float32"))
        self._cancel_crop_mode()

    def _apply_crop_with_corners(self, corners):
        self._set_busy(True)
        # Scale corners from display image to full resolution
        corners_arr = np.array(corners, dtype="float32")
        if (
            self._full_res_img is not None
            and self._orig_img is not None
            and self._full_res_img.size == self._orig_img.size
        ):
            scale_x = self._full_res_img.width  / self._orig_img.width
            scale_y = self._full_res_img.height / self._orig_img.height
            corners_arr[:, 0] *= scale_x
            corners_arr[:, 1] *= scale_y
            source_img = self._full_res_img
        else:
            # Source mismatch (e.g. A4 on right, photo on left): crop from left image directly.
            source_img = self._orig_img
        warp_fn = warp_perspective_to_a4 if self._is_general_a4_mode() else warp_perspective
        self._run_worker(
            warp_fn,
            (source_img, corners_arr),
            self._on_left_warp_done
        )

    def _on_left_warp_done(self, warped: Image.Image):
        self._set_busy(False)
        self._cancel_crop_mode()
        self._left_viewer.clear_corners()

        # Apply-crop behavior: move selected region directly into an A4 slot.
        cropped = warped.convert("RGB")

        # In General A4 mode, fill the full page with the cropped region.
        if self._is_general_a4_mode():
            self._place_image_on_general_a4(cropped)
            return

        if not self._is_a4_sheet_mode():
            self._place_id_on_a4(seed_from_current=False, add_new_page=False)

        if not self._is_a4_sheet_mode():
            self._status("⚠  تعذر إنشاء ورقة A4.")
            return

        slot_idx = self._selected_id_slot_idx
        if slot_idx is None:
            slot_idx = self._find_next_empty_slot()

        if slot_idx is None:
            if self._a4_sheet_mode == "photos":
                self._status("⚠  امتلأت جميع خانات الصور في ورقة A4.")
            else:
                self._status("⚠  امتلأت جميع خانات الهوية في ورقة A4.")
            return

        self._push_undo(self._id_canvas_img)
        self._insert_image_into_id_slot(cropped, slot_idx)
        if self._a4_sheet_mode == "photos":
            self._status(f"✅  تم نقل الجزء المحدد إلى خانة الصورة {slot_idx + 1}.")
        else:
            self._status(f"✅  تم نقل الجزء المحدد إلى خانة الهوية {slot_idx + 1}.")

    # ── Filters ────────────────────────────────────────────────────────────

    def _on_filter_changed(self, _index: int):
        if self._orig_img is None:
            return

        if self._is_a4_sheet_mode() or self._is_general_a4_mode():
            if self._full_res_img is None:
                return
            ftype = self._get_filter_type()
            try:
                base = self._full_res_img.copy().convert("RGB")
                result_full = enhance_image(base, ftype)
            except Exception as exc:
                self._status(f"⚠  خطأ في الفلتر: {exc}")
                return

            self._full_res_img = result_full.copy()
            self._orig_img = resize_for_preview(result_full, max_side=4000)
            self._left_viewer.set_image(self._orig_img.copy())
            self._sync_current_source_from_view()
            self._status("✅  تم تطبيق الفلتر على صورة المساحة 1.")
            return

        ftype  = self._get_filter_type()
        source = self._proc_img if self._proc_img else self._orig_img
        self._push_undo(source)
        try:
            result = enhance_image(
                self._orig_img if ftype == "original" else
                (self._proc_img if self._proc_img else self._orig_img),
                ftype
            )
        except Exception as exc:
            self._status(f"⚠  خطأ في الفلتر: {exc}")
            return
        self._proc_img = result
        self._right_viewer.set_image(result)
        self._commit_current_to_pages()
        self._sync_current_source_from_view()

    def _get_filter_type(self) -> str:
        mapping = {
            0: "original",
            1: "grayscale",
            2: "bw",
            3: "contrast",
            4: "sharpen",
        }
        return mapping.get(self._filter_combo.currentIndex(), "original")

    @staticmethod
    def _center_crop_to_ratio(img: Image.Image, target_ratio: float = 1.586) -> Image.Image:
        """Fallback crop to ID-like landscape ratio using center crop."""
        if img is None:
            return img

        w, h = img.size
        if w <= 1 or h <= 1:
            return img

        ratio = w / float(h)
        if ratio < 1.0:
            img = img.transpose(Image.Transpose.ROTATE_270)
            w, h = img.size
            ratio = w / float(h)

        if abs(ratio - target_ratio) < 0.03:
            return img

        if ratio > target_ratio:
            new_w = max(1, int(round(h * target_ratio)))
            left = max(0, (w - new_w) // 2)
            return img.crop((left, 0, left + new_w, h))

        new_h = max(1, int(round(w / target_ratio)))
        top = max(0, (h - new_h) // 2)
        return img.crop((0, top, w, top + new_h))

    def _prepare_id_image_for_slot(self, image: Image.Image) -> Image.Image:
        """Extract ID area before slot insertion; fallback to smart ratio crop."""
        if image is None:
            return image

        prepared = image.convert("RGB")
        try:
            cv_img = cv2.cvtColor(np.array(prepared), cv2.COLOR_RGB2BGR)
            ai_result = process_id_image(cv_img)
            if ai_result["success"] and ai_result["image"] is not None:
                cropped_rgb = cv2.cvtColor(ai_result["image"], cv2.COLOR_BGR2RGB)
                return self._center_crop_to_ratio(Image.fromarray(cropped_rgb), target_ratio=1.586)
        except Exception:
            pass

        try:
            cv_img = cv2.cvtColor(np.array(prepared), cv2.COLOR_RGB2BGR)
            result = detect_id_card(
                cv_img,
                max_detect_side=1400,
                aspect_range=(1.30, 1.80),
            )
            if result.found and result.cropped_image is not None and result.cropped_image.size > 0:
                cropped_rgb = cv2.cvtColor(result.cropped_image, cv2.COLOR_BGR2RGB)
                prepared = Image.fromarray(cropped_rgb)
        except Exception:
            pass

        return self._center_crop_to_ratio(prepared, target_ratio=1.586)

    def _prepare_multiple_id_images_for_slots(self, image: Image.Image, max_cards: int = 8) -> list[Image.Image]:
        """Extract multiple ID crops from one image; fallback to a single prepared crop."""
        if image is None:
            return []

        prepared_images: list[Image.Image] = []
        try:
            cv_img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            ai_result = process_id_image(cv_img)
            if ai_result["success"] and ai_result["image"] is not None:
                crop_rgb = cv2.cvtColor(ai_result["image"], cv2.COLOR_BGR2RGB)
                prepared_images.append(
                    self._center_crop_to_ratio(Image.fromarray(crop_rgb), target_ratio=1.586)
                )
        except Exception:
            prepared_images = []

        if prepared_images:
            return prepared_images

        try:
            cv_img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
            multi = detect_id_cards(
                cv_img,
                max_detect_side=1400,
                aspect_range=(1.20, 2.00),
                max_cards=max_cards,
            )
            for crop_bgr in multi:
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                pil_crop = Image.fromarray(crop_rgb)
                prepared_images.append(self._center_crop_to_ratio(pil_crop, target_ratio=1.586))
        except Exception:
            prepared_images = []

        if not prepared_images:
            prepared_images.append(self._prepare_id_image_for_slot(image))
        return prepared_images

    @staticmethod
    def _center_crop_to_ratio_generic(img: Image.Image, target_ratio: float) -> Image.Image:
        """Center-crop image to exact width/height ratio without forcing orientation."""
        if img is None:
            return img

        w, h = img.size
        if w <= 1 or h <= 1 or target_ratio <= 0:
            return img

        ratio = w / float(h)
        if abs(ratio - target_ratio) < 0.01:
            return img

        if ratio > target_ratio:
            new_w = max(1, int(round(h * target_ratio)))
            left = max(0, (w - new_w) // 2)
            return img.crop((left, 0, left + new_w, h))

        new_h = max(1, int(round(w / target_ratio)))
        top = max(0, (h - new_h) // 2)
        return img.crop((0, top, w, top + new_h))

    def _prepare_photo_image_for_slot(self, image: Image.Image) -> Image.Image:
        """Prepare photo crop for 3x4 cm portrait slots."""
        if image is None:
            return image

        target_ratio = 3.0 / 4.0  # width / height
        return self._center_crop_to_ratio_generic(image.convert("RGB"), target_ratio)

    # ── A4 Identity / Photos sheets ───────────────────────────────────────

    def _place_general_a4(self, seed_from_current: bool = True, add_new_page: bool = True):
        """Create a general-purpose A4 page and optionally fill it with current image."""
        if add_new_page:
            self._create_new_page_slot()

        dpi = 200
        a4_w, a4_h = 1654, 2339
        canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))

        self._id_slots = []
        self._next_id_slot_idx = 0
        self._selected_id_slot_idx = None
        self._hover_id_slot_idx = None
        self._move_source_slot_idx = None
        self._filled_id_slots.clear()
        self._id_canvas_img = canvas.copy()
        self._a4_sheet_mode = "general"

        seeded = bool(seed_from_current and self._proc_img is not None)
        if seeded:
            canvas = self._fit_image_to_general_a4(self._proc_img.copy())
            self._id_canvas_img = canvas.copy()

        self._proc_img = canvas
        self._show_workspace(True)
        if self._orig_img is not None:
            self._left_viewer.set_image(self._orig_img.copy())
        self._refresh_id_canvas_view()
        self._right_viewer._fit_to_view()
        self._commit_current_to_pages()
        if seeded:
            self._status("✅  تم إنشاء الصفحة العامة وملء الصورة بكامل ورقة A4.")
        else:
            self._status("✅  تم إنشاء الصفحة العامة بورقة A4.")

    def _fit_image_to_general_a4(self, image: Image.Image) -> Image.Image:
        """Fit the full image inside an A4 canvas without clipping corners."""
        if image is None:
            return Image.new("RGB", (1654, 2339), (255, 255, 255))

        a4_w, a4_h = 1654, 2339
        canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))

        fitted = image.convert("RGB").copy()
        fitted.thumbnail((a4_w, a4_h), Image.LANCZOS)

        px = (a4_w - fitted.width) // 2
        py = (a4_h - fitted.height) // 2
        canvas.paste(fitted, (px, py))
        return canvas

    def _place_image_on_general_a4(self, image: Image.Image):
        """Replace current general A4 content with an image fitted inside the full page."""
        if image is None:
            return
        if not self._is_general_a4_mode():
            self._place_general_a4(seed_from_current=False, add_new_page=False)
        if not self._is_general_a4_mode() or self._id_canvas_img is None:
            return

        self._push_undo(self._id_canvas_img)
        canvas = self._fit_image_to_general_a4(image)
        self._id_canvas_img = canvas.copy()
        self._proc_img = canvas
        self._refresh_id_canvas_view()
        self._right_viewer._fit_to_view()
        self._commit_current_to_pages()
        self._status("✅  تم وضع الصورة داخل كامل ورقة الصفحة العامة بدون قطع الزوايا.")

    def _place_photos_on_a4(self, seed_from_current: bool = True, add_new_page: bool = True):
        """Create an A4 page divided into photo-like slots (similar to ID page UX)."""
        if add_new_page:
            self._create_new_page_slot()

        dpi = 200
        a4_w, a4_h = 1654, 2339
        canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))

        # Photo slots: 3 x 4 cm portrait (width x height).
        slot_w_cm, slot_h_cm = 3.0, 4.0
        slot_w = int(round((slot_w_cm / 2.54) * dpi))
        slot_h = int(round((slot_h_cm / 2.54) * dpi))

        cols = max(1, a4_w // slot_w)
        rows = max(1, a4_h // slot_h)

        used_w = cols * slot_w
        used_h = rows * slot_h
        margin_x = (a4_w - used_w) // 2
        margin_y = (a4_h - used_h) // 2

        slots: list[tuple[int, int, int, int]] = []
        for r in range(rows):
            for c in range(cols):
                x1 = margin_x + c * slot_w
                y1 = margin_y + r * slot_h
                x2 = x1 + slot_w
                y2 = y1 + slot_h
                slots.append((x1, y1, x2, y2))

        self._id_slots = slots
        self._next_id_slot_idx = 0
        self._selected_id_slot_idx = None
        self._hover_id_slot_idx = None
        self._move_source_slot_idx = None
        self._filled_id_slots.clear()
        self._id_canvas_img = canvas.copy()
        self._a4_sheet_mode = "photos"

        inserted_count = 0
        if seed_from_current and self._proc_img is not None:
            self._push_undo(self._proc_img)
            slot_idx = self._find_next_empty_slot()
            if slot_idx is not None:
                x1, y1, x2, y2 = slots[slot_idx]
                sw, sh = (x2 - x1), (y2 - y1)
                card = self._prepare_photo_image_for_slot(self._proc_img.copy())
                card.thumbnail((int(sw * 0.94), int(sh * 0.94)), Image.LANCZOS)
                px = x1 + (sw - card.width) // 2
                py = y1 + (sh - card.height) // 2
                canvas.paste(card, (px, py))
                self._filled_id_slots.add(slot_idx)
                inserted_count = 1

            next_empty = self._find_next_empty_slot()
            self._next_id_slot_idx = next_empty if next_empty is not None else len(slots)

        self._id_canvas_img = canvas.copy()
        self._proc_img = canvas
        self._show_workspace(True)
        if self._orig_img is not None:
            self._left_viewer.set_image(self._orig_img.copy())
        self._refresh_id_canvas_view()
        self._commit_current_to_pages()
        if inserted_count > 0:
            self._status(f"✅  تم إنشاء صفحة الصور A4 بمقاس 3×4 سم عمودي وإدراج صورة تلقائياً ({cols} × {rows}).")
        else:
            self._status(f"✅  تم إنشاء صفحة الصور A4 بمقاس 3×4 سم عمودي ({cols} × {rows}).")

    def _place_id_on_a4(self, seed_from_current: bool = True, add_new_page: bool = True):
        """Create an A4 page divided into ID-card slots (8.6 x 5.4 cm)."""
        if add_new_page:
            self._create_new_page_slot()

        # A4 at 200 DPI = 1654 × 2339 pixels
        dpi = 200
        a4_w, a4_h = 1654, 2339
        canvas = Image.new("RGB", (a4_w, a4_h), (255, 255, 255))

        # ID size in cm -> pixels
        id_w_cm, id_h_cm = 8.6, 5.4
        id_w = int(round((id_w_cm / 2.54) * dpi))
        id_h = int(round((id_h_cm / 2.54) * dpi))

        cols = max(1, a4_w // id_w)
        rows = max(1, a4_h // id_h)

        used_w = cols * id_w
        used_h = rows * id_h
        margin_x = (a4_w - used_w) // 2
        margin_y = (a4_h - used_h) // 2

        # Draw slot grid
        slots: list[tuple[int, int, int, int]] = []
        for r in range(rows):
            for c in range(cols):
                x1 = margin_x + c * id_w
                y1 = margin_y + r * id_h
                x2 = x1 + id_w
                y2 = y1 + id_h
                slots.append((x1, y1, x2, y2))

        self._id_slots = slots
        self._next_id_slot_idx = 0
        self._selected_id_slot_idx = None
        self._hover_id_slot_idx = None
        self._move_source_slot_idx = None
        self._filled_id_slots.clear()
        self._id_canvas_img = canvas.copy()
        self._a4_sheet_mode = "id"

        inserted_count = 0
        if seed_from_current and self._proc_img is not None:
            self._push_undo(self._proc_img)
            prepared_images = self._prepare_multiple_id_images_for_slots(self._proc_img.copy(), max_cards=len(slots))

            for img in prepared_images:
                slot_idx = self._find_next_empty_slot()
                if slot_idx is None:
                    break

                x1, y1, x2, y2 = slots[slot_idx]
                slot_w = x2 - x1
                slot_h = y2 - y1

                card = img.copy()
                card.thumbnail((int(slot_w * 0.94), int(slot_h * 0.94)), Image.LANCZOS)
                px = x1 + (slot_w - card.width) // 2
                py = y1 + (slot_h - card.height) // 2
                canvas.paste(card, (px, py))

                self._filled_id_slots.add(slot_idx)
                inserted_count += 1

            next_empty = self._find_next_empty_slot()
            self._next_id_slot_idx = next_empty if next_empty is not None else len(slots)

        self._id_canvas_img = canvas.copy()

        self._proc_img = canvas
        self._show_workspace(True)
        # left viewer keeps the original image; only right viewer shows the A4 canvas
        if self._orig_img is not None:
            self._left_viewer.set_image(self._orig_img.copy())
        self._refresh_id_canvas_view()
        self._commit_current_to_pages()
        if inserted_count > 0:
            self._status(
                f"✅  تم إنشاء ورقة A4 وإدراج {inserted_count} هوية تلقائياً ({cols} × {rows})."
            )
        else:
            self._status(f"✅  تم تقسيم ورقة A4 إلى {rows * cols} بطاقات هوية ({cols} × {rows}).")

    def _is_id_a4_mode(self) -> bool:
        return bool(
            self._a4_sheet_mode == "id"
            and self._id_slots
            and self._id_canvas_img is not None
            and self._id_canvas_img.size == (1654, 2339)
        )

    def _is_a4_sheet_mode(self) -> bool:
        return bool(
            self._a4_sheet_mode in {"id", "photos"}
            and self._id_slots
            and self._id_canvas_img is not None
            and self._id_canvas_img.size == (1654, 2339)
        )

    def _is_general_a4_mode(self) -> bool:
        return bool(
            self._a4_sheet_mode == "general"
            and self._id_canvas_img is not None
            and self._id_canvas_img.size == (1654, 2339)
        )

    def _find_next_empty_slot(self) -> int | None:
        for i in range(len(self._id_slots)):
            if i not in self._filled_id_slots:
                return i
        return None

    def _slot_trash_rect(self, slot_idx: int) -> tuple[int, int, int, int] | None:
        if not (0 <= slot_idx < len(self._id_slots)):
            return None
        x1, y1, x2, y2 = self._id_slots[slot_idx]
        slot_w = max(1, x2 - x1)
        slot_h = max(1, y2 - y1)
        size = max(22, min(44, int(min(slot_w, slot_h) * 0.22)))
        inset = max(4, int(size * 0.22))
        rx2 = x2 - inset
        ry1 = y1 + inset
        rx1 = rx2 - size
        ry2 = ry1 + size
        return (rx1, ry1, rx2, ry2)

    def _slot_repeat_rect(self, slot_idx: int) -> tuple[int, int, int, int] | None:
        if self._a4_sheet_mode != "photos" or not (0 <= slot_idx < len(self._id_slots)):
            return None
        x1, y1, x2, y2 = self._id_slots[slot_idx]
        slot_w = max(1, x2 - x1)
        slot_h = max(1, y2 - y1)
        width = max(44, min(86, int(slot_w * 0.42)))
        height = max(22, min(34, int(slot_h * 0.2)))
        inset = max(4, int(height * 0.24))
        rx1 = x1 + inset
        ry1 = y1 + inset
        rx2 = rx1 + width
        ry2 = ry1 + height
        return (rx1, ry1, rx2, ry2)

    @staticmethod
    def _point_in_rect(x: float, y: float, rect: tuple[int, int, int, int] | None) -> bool:
        if rect is None:
            return False
        x1, y1, x2, y2 = rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def _refresh_id_canvas_view(self):
        if (not self._is_a4_sheet_mode() and not self._is_general_a4_mode()) or self._id_canvas_img is None:
            return

        preview = self._id_canvas_img.copy()
        draw_base = ImageDraw.Draw(preview)

        # Guides are preview-only and are not written into the saved/printed image.
        if self._is_a4_sheet_mode():
            for x1, y1, x2, y2 in self._id_slots:
                draw_base.rectangle((x1, y1, x2, y2), outline=(170, 170, 170), width=2)
        elif self._is_general_a4_mode():
            dpi = 200
            a4_w, a4_h = preview.size
            margin = int(round((0.7 / 2.54) * dpi))
            draw_base.rectangle((margin, margin, a4_w - margin, a4_h - margin), outline=(210, 210, 210), width=2)

        if self._is_a4_sheet_mode() and self._move_source_slot_idx is not None and 0 <= self._move_source_slot_idx < len(self._id_slots):
            x1, y1, x2, y2 = self._id_slots[self._move_source_slot_idx]
            draw_sel = ImageDraw.Draw(preview)
            draw_sel.rectangle((x1 + 1, y1 + 1, x2 - 1, y2 - 1), outline=(35, 134, 252), width=3)

        hs = self._hover_id_slot_idx
        if self._is_a4_sheet_mode() and hs is not None and hs in self._filled_id_slots:
            if self._a4_sheet_mode == "photos":
                repeat_rect = self._slot_repeat_rect(hs)
                if repeat_rect is not None:
                    x1, y1, x2, y2 = repeat_rect
                    draw = ImageDraw.Draw(preview)
                    draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=(35, 134, 252), outline=(255, 255, 255), width=2)
                    text_y = y1 + max(2, (y2 - y1 - 12) // 2)
                    draw.text((x1 + 8, text_y), "+ نسخ", fill=(255, 255, 255))
            rect = self._slot_trash_rect(hs)
            if rect is not None:
                x1, y1, x2, y2 = rect
                draw = ImageDraw.Draw(preview)
                draw.rectangle((x1, y1, x2, y2), fill=(201, 54, 46), outline=(255, 255, 255), width=2)
                # Simple trash-can glyph
                cx = (x1 + x2) // 2
                w = max(8, int((x2 - x1) * 0.38))
                h = max(8, int((y2 - y1) * 0.34))
                bx1 = cx - w // 2
                bx2 = cx + w // 2
                by1 = y1 + int((y2 - y1) * 0.42)
                by2 = by1 + h
                lid_y = by1 - max(2, int(h * 0.22))
                draw.rectangle((bx1, by1, bx2, by2), outline=(255, 255, 255), width=2)
                draw.line((bx1 - 2, lid_y, bx2 + 2, lid_y), fill=(255, 255, 255), width=2)
                draw.line((cx - 2, lid_y - 2, cx + 2, lid_y - 2), fill=(255, 255, 255), width=2)

        self._right_viewer.set_image(preview)

    def _delete_from_id_slot(self, slot_idx: int):
        if not self._is_a4_sheet_mode() or self._id_canvas_img is None:
            return
        if slot_idx not in self._filled_id_slots:
            return
        if not (0 <= slot_idx < len(self._id_slots)):
            return

        canvas = self._id_canvas_img.copy()
        x1, y1, x2, y2 = self._id_slots[slot_idx]
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((x1 + 1, y1 + 1, x2 - 1, y2 - 1), fill=(255, 255, 255))

        self._id_canvas_img = canvas.copy()
        self._proc_img = canvas
        self._filled_id_slots.discard(slot_idx)
        if self._selected_id_slot_idx == slot_idx:
            self._selected_id_slot_idx = None
        if self._move_source_slot_idx == slot_idx:
            self._move_source_slot_idx = None
        self._hover_id_slot_idx = None
        next_empty = self._find_next_empty_slot()
        self._next_id_slot_idx = next_empty if next_empty is not None else len(self._id_slots)

        self._refresh_id_canvas_view()
        self._commit_current_to_pages()
        self._status(f"🗑  تم حذف صورة الخانة {slot_idx + 1}.")

    def _insert_image_into_id_slot(self, image: Image.Image, slot_idx: int):
        """Insert an image into a target ID slot on the active A4 canvas."""
        if self._id_canvas_img is None or not (0 <= slot_idx < len(self._id_slots)):
            return

        x1, y1, x2, y2 = self._id_slots[slot_idx]
        slot_w = x2 - x1
        slot_h = y2 - y1

        card = image.copy()
        if self._a4_sheet_mode == "photos":
            card = self._prepare_photo_image_for_slot(card)
        card.thumbnail((int(slot_w * 0.94), int(slot_h * 0.94)), Image.LANCZOS)
        px = x1 + (slot_w - card.width) // 2
        py = y1 + (slot_h - card.height) // 2

        canvas = self._id_canvas_img.copy()
        canvas.paste(card, (px, py))

        self._id_canvas_img = canvas.copy()
        self._proc_img = canvas
        # Update المساحة 1 with the source photo if provided via _pending_slot_source
        if self._pending_slot_source is not None:
            self._append_source_image(self._pending_slot_source, select=True)
            self._pending_slot_source = None

        self._filled_id_slots.add(slot_idx)
        self._selected_id_slot_idx = None
        self._hover_id_slot_idx = None
        self._move_source_slot_idx = None
        next_empty = self._find_next_empty_slot()
        self._next_id_slot_idx = next_empty if next_empty is not None else len(self._id_slots)

        # only update right viewer (المساحة 2) with the A4 canvas
        self._refresh_id_canvas_view()
        self._commit_current_to_pages()

    def _repeat_photo_slot(self, slot_idx: int):
        if self._a4_sheet_mode != "photos" or self._id_canvas_img is None:
            return
        if slot_idx not in self._filled_id_slots or not (0 <= slot_idx < len(self._id_slots)):
            return

        empty_slots = [idx for idx in range(len(self._id_slots)) if idx not in self._filled_id_slots]
        if not empty_slots:
            self._status("⚠  لا توجد خانات فارغة لتكرار الصورة.")
            return

        count, ok = QInputDialog.getInt(
            self,
            "تكرار الصورة",
            "كم نسخة تريد من هذه الصورة؟",
            1,
            1,
            len(empty_slots),
            1,
        )
        if not ok:
            return

        sx1, sy1, sx2, sy2 = self._id_slots[slot_idx]
        source_crop = self._id_canvas_img.crop((sx1 + 2, sy1 + 2, sx2 - 2, sy2 - 2))

        canvas = self._id_canvas_img.copy()
        draw = ImageDraw.Draw(canvas)

        for target_idx in empty_slots[:count]:
            tx1, ty1, tx2, ty2 = self._id_slots[target_idx]
            draw.rectangle((tx1 + 1, ty1 + 1, tx2 - 1, ty2 - 1), fill=(255, 255, 255))
            canvas.paste(source_crop, (tx1 + 2, ty1 + 2))
            self._filled_id_slots.add(target_idx)

        self._id_canvas_img = canvas.copy()
        self._proc_img = canvas
        self._selected_id_slot_idx = None
        self._move_source_slot_idx = None
        self._hover_id_slot_idx = slot_idx
        next_empty = self._find_next_empty_slot()
        self._next_id_slot_idx = next_empty if next_empty is not None else len(self._id_slots)

        self._refresh_id_canvas_view()
        self._commit_current_to_pages()
        self._status(f"✅  تم تكرار الصورة إلى {count} خانة إضافية.")

    def _paste_into_id_slot(self, path: str, preferred_slot_idx: int | None = None):
        if not self._is_a4_sheet_mode():
            self._load_file(path)
            return

        slot_idx = preferred_slot_idx
        if slot_idx is None:
            slot_idx = self._find_next_empty_slot()

        if slot_idx is None:
            self._status("⚠  امتلأت جميع خانات الهوية في ورقة A4.")
            return

        try:
            dropped = Image.open(path).convert("RGB")
        except Exception as exc:
            QMessageBox.warning(self, "خطأ في الفتح", f"تعذر فتح الصورة:\n{exc}")
            return

        original_dropped = dropped.copy()
        if self._is_id_a4_mode():
            dropped = self._prepare_id_image_for_slot(dropped)

        self._push_undo(self._id_canvas_img)
        self._pending_slot_source = original_dropped  # show in المساحة 1
        self._insert_image_into_id_slot(dropped, slot_idx)
        if self._a4_sheet_mode == "photos":
            self._status(f"✅  تمت إضافة الصورة إلى خانة الصورة {slot_idx + 1} من {len(self._id_slots)}.")
        else:
            self._status(f"✅  تمت إضافة الصورة إلى خانة الهوية {slot_idx + 1} من {len(self._id_slots)}.")

    def _move_or_swap_slot_image(self, source_idx: int, target_idx: int):
        """Move image between slots; swap when target is already filled."""
        if not self._is_a4_sheet_mode() or self._id_canvas_img is None:
            return
        if source_idx == target_idx:
            return
        if source_idx not in self._filled_id_slots:
            return
        if not (0 <= source_idx < len(self._id_slots) and 0 <= target_idx < len(self._id_slots)):
            return

        canvas = self._id_canvas_img.copy()
        draw = ImageDraw.Draw(canvas)

        sx1, sy1, sx2, sy2 = self._id_slots[source_idx]
        tx1, ty1, tx2, ty2 = self._id_slots[target_idx]

        src_crop = self._id_canvas_img.crop((sx1 + 2, sy1 + 2, sx2 - 2, sy2 - 2))
        target_had_image = target_idx in self._filled_id_slots
        dst_crop = None
        if target_had_image:
            dst_crop = self._id_canvas_img.crop((tx1 + 2, ty1 + 2, tx2 - 2, ty2 - 2))

        draw.rectangle((sx1 + 1, sy1 + 1, sx2 - 1, sy2 - 1), fill=(255, 255, 255))
        draw.rectangle((tx1 + 1, ty1 + 1, tx2 - 1, ty2 - 1), fill=(255, 255, 255))

        canvas.paste(src_crop, (tx1 + 2, ty1 + 2))
        if target_had_image and dst_crop is not None:
            canvas.paste(dst_crop, (sx1 + 2, sy1 + 2))

        self._id_canvas_img = canvas.copy()
        self._proc_img = canvas
        if target_had_image:
            self._filled_id_slots.add(source_idx)
            self._filled_id_slots.add(target_idx)
        else:
            self._filled_id_slots.discard(source_idx)
            self._filled_id_slots.add(target_idx)

        self._selected_id_slot_idx = target_idx
        self._hover_id_slot_idx = None
        self._move_source_slot_idx = None
        next_empty = self._find_next_empty_slot()
        self._next_id_slot_idx = next_empty if next_empty is not None else len(self._id_slots)

        self._refresh_id_canvas_view()
        self._commit_current_to_pages()

        if self._a4_sheet_mode == "photos":
            if target_had_image:
                self._status(f"✅  تم تبديل موقعي الصورتين بين الخانتين {source_idx + 1} و {target_idx + 1}.")
            else:
                self._status(f"✅  تم نقل الصورة إلى خانة الصورة {target_idx + 1}.")
        else:
            if target_had_image:
                self._status(f"✅  تم تبديل موقعي الهويتين بين الخانتين {source_idx + 1} و {target_idx + 1}.")
            else:
                self._status(f"✅  تم نقل الصورة إلى خانة الهوية {target_idx + 1}.")

    def _slot_index_from_right_viewer_pos(self, pos) -> int | None:
        if not self._is_a4_sheet_mode():
            return None
        img_pt = self._right_viewer._widget_to_image(pos)
        if img_pt is None:
            return None
        x, y = img_pt
        for i, (x1, y1, x2, y2) in enumerate(self._id_slots):
            if x1 <= x <= x2 and y1 <= y <= y2:
                return i
        return None

    def _on_right_viewer_mouse_press(self, event):
        if self._is_a4_sheet_mode() and event.button() == Qt.LeftButton:
            img_pt = self._right_viewer._widget_to_image(event.pos())
            if img_pt is not None:
                x, y = img_pt
                slot_idx = self._slot_index_from_right_viewer_pos(event.pos())
                if slot_idx is not None and slot_idx in self._filled_id_slots:
                    if self._point_in_rect(x, y, self._slot_trash_rect(slot_idx)):
                        self._delete_from_id_slot(slot_idx)
                        return
                    if self._point_in_rect(x, y, self._slot_repeat_rect(slot_idx)):
                        self._push_undo(self._id_canvas_img)
                        self._repeat_photo_slot(slot_idx)
                        return

                if self._move_source_slot_idx is not None and slot_idx is not None:
                    if slot_idx == self._move_source_slot_idx:
                        self._move_source_slot_idx = None
                        self._refresh_id_canvas_view()
                        self._status("تم إلغاء وضع نقل الصورة.")
                        return
                    self._push_undo(self._id_canvas_img)
                    self._move_or_swap_slot_image(self._move_source_slot_idx, slot_idx)
                    return

                if slot_idx is not None:
                    self._selected_id_slot_idx = slot_idx
                    if slot_idx in self._filled_id_slots:
                        self._move_source_slot_idx = slot_idx
                        self._refresh_id_canvas_view()
                        self._status(f"📌  تم تحديد الصورة في الخانة {slot_idx + 1}. انقر خانة أخرى لنقلها أو تبديلها.")
                        return
                    self._move_source_slot_idx = None
                    self._status(f"📌  تم تحديد الخانة {slot_idx + 1}. اسحب الصورة وأفلِتها داخل الورقة.")
        self._right_viewer_base_mouse_press(event)

    def _on_right_viewer_mouse_move(self, event):
        if self._is_a4_sheet_mode():
            slot_idx = self._slot_index_from_right_viewer_pos(event.pos())
            hover = slot_idx if (slot_idx is not None and slot_idx in self._filled_id_slots) else None
            if hover != self._hover_id_slot_idx:
                self._hover_id_slot_idx = hover
                self._refresh_id_canvas_view()
        self._right_viewer_base_mouse_move(event)

    def _on_right_viewer_leave(self, event):
        if self._hover_id_slot_idx is not None:
            self._hover_id_slot_idx = None
            self._refresh_id_canvas_view()
        self._right_viewer_base_leave(event)

    # ── Save / Export ──────────────────────────────────────────────────────

    def _save_image(self):
        if self._proc_img is None:
            QMessageBox.warning(self, "لا توجد صورة", "لا يوجد شيء للحفظ. عالج صورة أولاً.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "حفظ الصورة", "مستند_ممسوح",
            "JPEG (*.jpg *.jpeg);;PNG (*.png);;كل الملفات (*)"
        )
        if not path:
            return

        try:
            ext = Path(path).suffix.lower()
            img = self._proc_img.convert("RGB")
            if ext in (".jpg", ".jpeg"):
                img.save(path, "JPEG", quality=95)
            else:
                img.save(path, "PNG")
            self._status(f"💾  تم الحفظ: {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "خطأ في الحفظ", f"تعذر حفظ الملف:\n{exc}")

    def _print_a4_page(self):
        if (not self._is_a4_sheet_mode() and not self._is_general_a4_mode()) or self._id_canvas_img is None:
            QMessageBox.information(self, "طباعة A4", "افتح صفحة A4 (هوية أو صور) أولاً ثم أعد المحاولة.")
            return

        printer = QPrinter(QPrinter.HighResolution)
        printer.setPageSize(QPrinter.A4)
        printer.setOrientation(QPrinter.Portrait)
        printer.setResolution(A4_PRINT_DPI)

        dlg = QPrintDialog(printer, self)
        dlg.setWindowTitle("طباعة ورقة A4")
        if dlg.exec_() != QPrintDialog.Accepted:
            return

        self._status("جاري إرسال الصورة إلى الطابعة…")
        QApplication.processEvents()
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            pixmap = pil_to_qpixmap(self._id_canvas_img.convert("RGB"))
            painter = QPainter(printer)
            try:
                page_rect = printer.pageRect()
                page_w = int(page_rect.width())
                page_h = int(page_rect.height())
                if abs(pixmap.width() - page_w) <= 2 and abs(pixmap.height() - page_h) <= 2:
                    target = pixmap
                else:
                    target = pixmap.scaled(
                        page_rect.size(),
                        Qt.KeepAspectRatio,
                        Qt.FastTransformation,
                    )
                x = page_rect.x() + (page_rect.width() - target.width()) // 2
                y = page_rect.y() + (page_rect.height() - target.height()) // 2
                painter.drawPixmap(x, y, target)
            finally:
                painter.end()
        except Exception as exc:
            QMessageBox.warning(self, "خطأ في الطباعة", f"تعذرت الطباعة:\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._status("🖨  تم إرسال ورقة A4 إلى الطابعة.")

    def _export_pdf(self):
        if not reportlab_available():
            QMessageBox.warning(self, "reportlab غير مثبت",
                                "reportlab غير مثبت.\n"
                                "ثبّته بـ:  pip install reportlab")
            return

        # Commit current page first
        self._commit_current_to_pages()
        pages = self._page_panel.get_pages()

        if not pages:
            if self._proc_img:
                pages = [self._proc_img]
            else:
                QMessageBox.warning(self, "لا توجد صفحات", "لا توجد صور للتصدير.")
                return

        path, _ = QFileDialog.getSaveFileName(
            self, "تصدير PDF", "مستند_ممسوح.pdf",
            "PDF (*.pdf);;كل الملفات (*)"
        )
        if not path:
            return

        self._set_busy(True)
        self._status("جاري تصدير PDF…")
        self._run_worker(export_pdf, (pages, path), self._on_pdf_done, error_prefix="فشل تصدير PDF")

    def _on_pdf_done(self, _):
        self._set_busy(False)
        self._status("📄  تم تصدير PDF بنجاح.")

    # ── Rotation ─────────────────────────────────────────────────────────

    def _rotate_right(self):
        self._rotate_current(clockwise=True)

    def _rotate_left(self):
        self._rotate_current(clockwise=False)

    def _rotate_current(self, clockwise: bool):
        if self._orig_img is None:
            self._status("⚠  لم يتم تحميل صورة.")
            return

        op = Image.Transpose.ROTATE_270 if clockwise else Image.Transpose.ROTATE_90

        # In A4 mode, keep area 2 (A4 canvas) unchanged and rotate source in area 1 only.
        if self._is_a4_sheet_mode():
            if self._full_res_img is not None:
                self._full_res_img = self._full_res_img.transpose(op)
                self._orig_img = resize_for_preview(self._full_res_img, max_side=4000)
            else:
                self._orig_img = self._orig_img.transpose(op)
            self._corners = None
            self._left_viewer.set_image(self._orig_img)
            self._left_viewer.clear_corners()
            self._cancel_crop_mode()
            self._sync_current_source_from_view()
            self._update_info()
            self._status("↻  تم تدوير صورة المساحة 1.")
            return

        self._push_undo(self._proc_img)

        if self._orig_img is not None:
            self._orig_img = self._orig_img.transpose(op)
        if self._full_res_img is not None:
            self._full_res_img = self._full_res_img.transpose(op)
        if self._proc_img is not None:
            self._proc_img = self._proc_img.transpose(op)

        self._corners = None
        self._left_viewer.set_image(self._full_res_img if self._full_res_img is not None else self._orig_img)
        self._left_viewer.clear_corners()
        self._right_viewer.set_image(self._proc_img)
        self._cancel_crop_mode()
        self._sync_current_source_from_view()
        self._commit_current_to_pages()
        self._update_info()
        self._status("↻  تم تدوير الصورة.")

    # ── Undo / Redo ────────────────────────────────────────────────────────

    def _undo(self):
        if not self._undo_stack:
            self._status("لا يوجد شيء للتراجع.")
            return
        self._redo_stack.append(self._proc_img.copy() if self._proc_img else None)
        self._proc_img = self._undo_stack.pop()
        self._right_viewer.set_image(self._proc_img)
        self._status("↩  تراجع.")

    def _redo(self):
        if not self._redo_stack:
            self._status("لا يوجد شيء للإعادة.")
            return
        self._undo_stack.append(self._proc_img.copy() if self._proc_img else None)
        self._proc_img = self._redo_stack.pop()
        self._right_viewer.set_image(self._proc_img)
        self._status("↪  إعادة.")

    def _reset_to_original(self):
        if self._orig_img is None:
            return
        self._push_undo(self._proc_img)
        self._proc_img = self._orig_img.copy()
        self._right_viewer.set_image(self._proc_img)
        self._filter_combo.setCurrentIndex(0)
        self._status("تمت الإعادة للأصل.")

    # ── Fit views ──────────────────────────────────────────────────────────

    def _fit_views(self):
        self._left_viewer._fit_to_view()
        self._right_viewer._fit_to_view()

    # ── Drag & Drop ────────────────────────────────────────────────────────

    @staticmethod
    def _extract_dropped_image_paths(event):
        if not event.mimeData().hasUrls():
            return []

        allowed = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
        paths = []
        for url in event.mimeData().urls():
            local_path = url.toLocalFile()
            if local_path and Path(local_path).suffix.lower() in allowed:
                paths.append(local_path)
        return paths

    def _drag_enter(self, event):
        if self._extract_dropped_image_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def _drop_event(self, event):
        paths = self._extract_dropped_image_paths(event)
        if paths:
            if self._is_a4_sheet_mode():
                for i, path in enumerate(paths):
                    preferred = self._selected_id_slot_idx if i == 0 else None
                    self._paste_into_id_slot(path, preferred)
            elif self._is_general_a4_mode():
                try:
                    dropped = Image.open(paths[0]).convert("RGB")
                except Exception as exc:
                    QMessageBox.warning(self, "خطأ في الفتح", f"تعذر فتح الصورة:\n{exc}")
                    event.ignore()
                    return
                self._pending_slot_source = dropped.copy()
                self._orig_img = dropped.copy()
                self._full_res_img = dropped.copy()
                self._left_viewer.set_image(dropped.copy())
                self._place_image_on_general_a4(dropped)
            elif self._proc_img is not None:
                # Preserve existing pages — load new image into a new page slot.
                self._load_as_new_page(paths[0])
            else:
                self._load_file(paths[0])
            event.acceptProposedAction()
        else:
            self._status("⚠  الملف المسحوب ليس صورة مدعومة.")
            event.ignore()

    def dragEnterEvent(self, event):
        self._drag_enter(event)

    def dropEvent(self, event):
        self._drop_event(event)

    # ── Page panel slots ───────────────────────────────────────────────────

    def _on_page_selected(self, index: int):
        if self._suspend_page_selected:
            return
        pages = self._page_panel.get_pages()
        if 0 <= index < len(pages):
            img = pages[index]
            self._clear_source_gallery()
            self._append_source_image(img, select=True)
            self._id_slots = []
            self._next_id_slot_idx = 0
            self._selected_id_slot_idx = None
            self._hover_id_slot_idx = None
            self._move_source_slot_idx = None
            self._filled_id_slots.clear()
            self._id_canvas_img = None
            self._a4_sheet_mode = None
            self._orig_img = img
            self._proc_img = img.copy()
            self._full_res_img = img.copy()
            self._cancel_crop_mode()
            self._left_viewer.set_image(img)
            self._right_viewer.set_image(img.copy())
            self._update_info()
            self._status(f"تم اختيار الصفحة {index + 1}.")

    def _on_page_deleted(self, index: int):
        self._page_panel.remove_page(index)
        self._update_info()
        self._status(f"تم حذف الصفحة {index + 1}.")
        # If no pages left, clear viewers
        if self._page_panel.page_count() == 0:
            self._clear_source_gallery()
            self._orig_img = None
            self._proc_img = None
            self._id_canvas_img = None
            self._hover_id_slot_idx = None
            self._move_source_slot_idx = None
            self._a4_sheet_mode = None
            self._cancel_crop_mode()
            self._left_viewer.set_image(None)
            self._right_viewer.set_image(None)
            self._show_workspace(False)

    # ── Background worker runner ───────────────────────────────────────────

    def _run_worker(self, fn, args, on_done, error_prefix="Error"):
        """Run *fn(*args)* in a background QThread; call *on_done(result)* when done."""
        worker = Worker(fn, *args)
        worker.finished.connect(on_done)
        worker.finished.connect(worker.deleteLater)
        worker.error.connect(lambda msg: self._on_worker_error(f"{error_prefix}: {msg}"))
        worker.error.connect(worker.deleteLater)
        self._worker_thread = worker
        worker.start()

    def _on_worker_error(self, msg: str):
        self._set_busy(False)
        self._status(f"⚠  {msg}")
        QMessageBox.warning(self, "خطأ في المعالجة", msg)

    # ── About ──────────────────────────────────────────────────────────────────

    def _show_about(self):
        QMessageBox.about(
            self, "حول ماسح المستندات",
            "<h2>ماسح المستندات</h2>"
            "<p>تطبيق احترافي لمسح المستندات.</p>"
            "<p><b>التقنيات:</b> Python · PyQt5 · OpenCV · Pillow · reportlab</p>"
            "<p>الكشف الذكي يتطلب <code>ultralytics</code> (اختياري).</p>"
        )
