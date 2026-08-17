"""
pdf_export.py
Combines a list of PIL Images into a multi-page A4 PDF using reportlab.
"""

from __future__ import annotations
import io
from pathlib import Path
from PIL import Image

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Image as RLImage, Spacer
    from reportlab.lib.units import mm
    _REPORTLAB_AVAILABLE = True
except ImportError:
    _REPORTLAB_AVAILABLE = False


# A4 dimensions in points
A4_W, A4_H = A4          # 595.28, 841.89 pt
MARGIN      = 10 * mm    # 10 mm margin on each side


def reportlab_available() -> bool:
    return _REPORTLAB_AVAILABLE


def export_pdf(images: list[Image.Image], output_path: str | Path) -> None:
    """
    Save *images* as a multi-page A4 PDF at *output_path*.

    Each image is scaled to fit within the A4 printable area while
    preserving its aspect ratio.

    Raises
    ------
    ImportError  – when reportlab is not installed
    ValueError   – when *images* is empty
    OSError      – on file-write failure
    """
    if not _REPORTLAB_AVAILABLE:
        raise ImportError(
            "reportlab is not installed. "
            "Install it with:  pip install reportlab"
        )

    if not images:
        raise ValueError("No images provided for PDF export.")

    output_path = str(output_path)
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
    )

    printable_w = A4_W - 2 * MARGIN
    printable_h = A4_H - 2 * MARGIN

    story = []
    for idx, pil_img in enumerate(images):
        img_bytes = _pil_to_bytes(pil_img)

        # Scale to fit within printable area
        iw, ih = pil_img.size
        scale   = min(printable_w / iw, printable_h / ih)
        draw_w  = iw * scale
        draw_h  = ih * scale

        rl_img = RLImage(img_bytes, width=draw_w, height=draw_h)
        story.append(rl_img)

        # Add a page break after every image except the last
        if idx < len(images) - 1:
            story.append(_PageBreak())

    doc.build(story)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pil_to_bytes(pil_img: Image.Image) -> io.BytesIO:
    """Encode a PIL image as JPEG bytes in a BytesIO buffer."""
    buf = io.BytesIO()
    rgb = pil_img.convert("RGB")
    rgb.save(buf, format="JPEG", quality=92)
    buf.seek(0)
    return buf


class _PageBreak:
    """Minimal reportlab flowable that forces a page break."""

    def wrap(self, availWidth, availHeight):
        return 0, 0

    def draw(self):
        pass

    def splitOn(self, availWidth, availHeight):
        return [self]

    # reportlab calls these
    def getSpaceBefore(self): return 0
    def getSpaceAfter(self):  return 0

    def drawOn(self, canvas, x, y, _sW=0):
        canvas.showPage()
