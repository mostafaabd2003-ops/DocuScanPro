"""
image_viewer.py
A QLabel-derived widget that supports:
  - Fit-to-widget image display
  - Zoom (mouse wheel) + Pan (middle-button drag / right-drag)
  - 4-point manual selection (left-click to place corners)
"""

from __future__ import annotations
from PyQt5.QtWidgets import QLabel, QSizePolicy, QGraphicsOpacityEffect
from PyQt5.QtGui  import (QPixmap, QImage, QPainter, QPen, QBrush,
                           QColor, QCursor, QWheelEvent)
from PyQt5.QtCore import Qt, QPoint, QPointF, pyqtSignal, QRectF, QPropertyAnimation, QTimer
from PIL import Image
import numpy as np


def pil_to_qpixmap(pil_img: Image.Image) -> QPixmap:
    """Convert a PIL Image to a QPixmap."""
    rgb = pil_img.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    # Force a deep copy so Qt does not keep a pointer to temporary Python bytes.
    qimg = QImage(
        data,
        rgb.width,
        rgb.height,
        rgb.width * 3,
        QImage.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(qimg)


class ImageViewer(QLabel):
    """
    Widget that renders a PIL image with zoom/pan, and optionally lets the
    user click to define 4 corners for manual crop.

    Signals
    -------
    cornersChanged(list)  –  emitted whenever the 4 corner list changes
    """

    cornersChanged = pyqtSignal(list)   # list of (x,y) in *image* coordinates

    CORNER_RADIUS = 8   # px for drawing handles

    def __init__(self, parent=None, label_text: str = ""):
        super().__init__(parent)
        self._label_text  = label_text
        self._pil_img     : Image.Image | None = None
        self._pixmap_orig : QPixmap     | None = None

        # Zoom / pan state
        self._zoom   = 1.0
        self._offset = QPointF(0, 0)
        self._pan_last: QPoint | None = None

        # Manual crop corners (image coordinates, up to 4)
        self._corners: list[tuple[float, float]] = []
        self._crop_mode   = False
        self._drag_idx    = -1          # which corner is being dragged
        self._drag_thresh = 15          # px hit-test radius

        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 200)
        self.setCursor(Qt.CrossCursor)

        # Smooth fade animation when a new image is shown
        self._opacity_effect = QGraphicsOpacityEffect(self)
        self._opacity_effect.setOpacity(1.0)
        self.setGraphicsEffect(self._opacity_effect)
        self._fade_anim = QPropertyAnimation(self._opacity_effect, b"opacity", self)
        self._fade_anim.setDuration(220)

        self._update_placeholder()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_image(self, pil_img: Image.Image | None):
        self._pil_img = pil_img
        self._corners = []
        self._zoom    = 1.0
        self._offset  = QPointF(0, 0)
        if pil_img is None:
            self._pixmap_orig = None
            self._update_placeholder()
        else:
            self._pixmap_orig = pil_to_qpixmap(pil_img)
            self._fit_to_view()
            self._animate_fade_in()
        self.update()

    def set_crop_mode(self, enabled: bool):
        self._crop_mode = enabled
        self._corners   = []
        self.cornersChanged.emit([])
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        self.update()

    def get_corners(self) -> list[tuple[float, float]]:
        """Return corners in image coordinates."""
        return list(self._corners)

    def set_corners(self, corners: list[tuple[float, float]]):
        self._corners = list(corners)
        self.cornersChanged.emit(self._corners)
        self.update()

    def clear_corners(self):
        self._corners = []
        self.cornersChanged.emit([])
        self.update()

    # ------------------------------------------------------------------
    # Qt events
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._pixmap_orig:
            self._fit_to_view()

    def wheelEvent(self, event: QWheelEvent):
        if self._pixmap_orig is None:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self._zoom = max(0.1, min(self._zoom * factor, 20.0))
        self.update()

    def mousePressEvent(self, event):
        if self._pixmap_orig is None:
            return

        if event.button() == Qt.MiddleButton or event.button() == Qt.RightButton:
            self._pan_last = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.LeftButton:
            img_pt = self._widget_to_image(event.pos())
            if img_pt is None:
                return

            if self._crop_mode:
                # Check if clicking near an existing corner (to drag)
                hit = self._hit_corner(event.pos())
                if hit >= 0:
                    self._drag_idx = hit
                elif len(self._corners) < 4:
                    self._corners.append(img_pt)
                    self.cornersChanged.emit(self._corners)
                    self.update()

    def mouseMoveEvent(self, event):
        if self._pixmap_orig is None:
            return

        if self._pan_last is not None:
            delta       = event.pos() - self._pan_last
            self._offset += QPointF(delta)
            self._pan_last = event.pos()
            self.update()
            return

        if self._drag_idx >= 0 and self._crop_mode:
            img_pt = self._widget_to_image(event.pos())
            if img_pt:
                self._corners[self._drag_idx] = img_pt
                self.cornersChanged.emit(self._corners)
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._pan_last = None
            self.setCursor(Qt.CrossCursor if self._crop_mode else Qt.ArrowCursor)
        if event.button() == Qt.LeftButton:
            self._drag_idx = -1

    def mouseDoubleClickEvent(self, event):
        """Double-click resets zoom/pan."""
        if self._pixmap_orig:
            self._fit_to_view()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        painter.fillRect(self.rect(), QColor("#1e1e2e"))

        if self._pixmap_orig is None:
            # Placeholder text
            painter.setPen(QColor("#555577"))
            painter.drawText(self.rect(), Qt.AlignCenter, self._label_text or "No Image")
            return

        # Draw zoomed/panned image
        draw_rect = self._draw_rect()
        painter.drawPixmap(draw_rect.toRect(), self._pixmap_orig)

        # Draw crop overlay
        if self._crop_mode or len(self._corners) == 4:
            self._draw_overlay(painter)

    # ------------------------------------------------------------------
    # Internal geometry helpers
    # ------------------------------------------------------------------

    def _fit_to_view(self):
        """Reset zoom so the image fits the widget."""
        if self._pixmap_orig is None:
            return
        pw, ph = self._pixmap_orig.width(), self._pixmap_orig.height()
        ww, wh = self.width(), self.height()
        if ww <= 0 or wh <= 0:
            # Widget not yet laid out - retry shortly
            QTimer.singleShot(30, self._fit_to_view)
            return
        self._zoom   = max(0.01, min(ww / pw, wh / ph) * 0.97)
        self._offset = QPointF(0, 0)
        self.update()

    def _draw_rect(self) -> QRectF:
        """Compute the on-screen rect for the current zoom/pan."""
        if self._pixmap_orig is None:
            return QRectF()
        pw = self._pixmap_orig.width()  * self._zoom
        ph = self._pixmap_orig.height() * self._zoom
        cx = (self.width()  - pw) / 2 + self._offset.x()
        cy = (self.height() - ph) / 2 + self._offset.y()
        return QRectF(cx, cy, pw, ph)

    def _widget_to_image(self, widget_pt: QPoint):
        """Convert widget pixel -> image pixel.  Returns None if outside image."""
        r = self._draw_rect()
        if r.width() <= 0:
            return None
        ix = (widget_pt.x() - r.x()) / r.width()  * (self._pixmap_orig.width()  - 1)
        iy = (widget_pt.y() - r.y()) / r.height() * (self._pixmap_orig.height() - 1)
        ix = max(0, min(ix, self._pixmap_orig.width()  - 1))
        iy = max(0, min(iy, self._pixmap_orig.height() - 1))
        return (ix, iy)

    def _image_to_widget(self, img_pt: tuple) -> QPointF:
        """Convert image pixel -> widget pixel."""
        r  = self._draw_rect()
        wx = r.x() + img_pt[0] / (self._pixmap_orig.width()  - 1) * r.width()
        wy = r.y() + img_pt[1] / (self._pixmap_orig.height() - 1) * r.height()
        return QPointF(wx, wy)

    def _hit_corner(self, widget_pt: QPoint) -> int:
        """Return index of a corner within drag threshold, or -1."""
        for i, c in enumerate(self._corners):
            wp = self._image_to_widget(c)
            dx = widget_pt.x() - wp.x()
            dy = widget_pt.y() - wp.y()
            if (dx*dx + dy*dy) ** 0.5 <= self._drag_thresh:
                return i
        return -1

    def _update_placeholder(self):
        self.setText(self._label_text)
        self.setStyleSheet("color: #555577; font-size: 16px;")

    def _animate_fade_in(self):
        self._fade_anim.stop()
        self._opacity_effect.setOpacity(0.0)
        self._fade_anim.setStartValue(0.0)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.start()

    # ------------------------------------------------------------------
    # Overlay drawing
    # ------------------------------------------------------------------

    def _draw_overlay(self, painter: QPainter):
        if len(self._corners) < 1:
            return

        pts = [self._image_to_widget(c) for c in self._corners]

        # Semi-transparent fill when all 4 corners are set
        if len(pts) == 4:
            from PyQt5.QtGui import QPolygonF
            poly = QPolygonF(pts)
            painter.setBrush(QBrush(QColor(0, 200, 100, 40)))
            painter.setPen(QPen(QColor("#00e676"), 2, Qt.SolidLine))
            painter.drawPolygon(poly)

        # Corner handles
        for i, pt in enumerate(pts):
            color = QColor("#ff5252") if i == self._drag_idx else QColor("#00e676")
            painter.setBrush(QBrush(color))
            painter.setPen(QPen(Qt.white, 1))
            painter.drawEllipse(pt, self.CORNER_RADIUS, self.CORNER_RADIUS)
            painter.setPen(QPen(Qt.white, 1))
            painter.drawText(int(pt.x()) + 10, int(pt.y()) - 5, str(i + 1))
