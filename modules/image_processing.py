"""
image_processing.py
Handles all OpenCV-based image processing operations:
- Document detection via edge/contour analysis
- Perspective correction (warp)
- Image enhancement filters
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pil_to_cv(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL Image (RGB) to OpenCV ndarray (BGR)."""
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv_to_pil(cv_img: np.ndarray) -> Image.Image:
    """Convert OpenCV ndarray (BGR/Gray) to PIL Image (RGB)."""
    if len(cv_img.shape) == 2:
        return Image.fromarray(cv_img)
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def resize_for_preview(pil_img: Image.Image, max_side: int = 1600) -> Image.Image:
    """Downscale if either dimension exceeds max_side (preserves aspect ratio)."""
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img
    scale = max_side / max(w, h)
    return pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 points as: top-left, top-right, bottom-right, bottom-left.
    Works for arbitrary convex quads.
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left  has smallest sum
    rect[2] = pts[np.argmax(s)]   # bot-right has largest  sum
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right has smallest diff
    rect[3] = pts[np.argmax(diff)]  # bot-left  has largest  diff
    return rect


# ---------------------------------------------------------------------------
# Document detection
# ---------------------------------------------------------------------------

def _quad_ratio_score(quad: np.ndarray) -> float:
    """Return how close a quad is to common document aspect ratios."""
    pts = order_points(quad.reshape(4, 2).astype("float32"))
    tl, tr, br, bl = pts
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    if height <= 0:
        return -999.0
    ratio = width / height
    if ratio < 1:
        ratio = 1.0 / ratio
    targets = [1.585, 1.414, 1.294, 1.0]
    return -min(abs(ratio - target) for target in targets)

def detect_document(pil_img: Image.Image):
    """
    Detect the largest 4-point document contour in *pil_img*.

    Returns
    -------
    corners : np.ndarray shape (4,2) float32  - ordered quad corners,
              OR None if no quad was found.
    debug_img : PIL.Image  - original image with detected contour overlaid.
    """
    work = resize_for_preview(pil_img, max_side=800)
    scale_x = pil_img.width / work.width
    scale_y = pil_img.height / work.height

    cv_img = pil_to_cv(work)
    orig = cv_img.copy()

    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    best_quad = None
    best_score = -999.0
    min_area = 0.02 * cv_img.shape[0] * cv_img.shape[1]
    max_area = 0.95 * cv_img.shape[0] * cv_img.shape[1]

    for cnt in contours[:25]:
        peri = cv2.arcLength(cnt, True)
        for eps_factor in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            area = cv2.contourArea(approx)
            if area < min_area or area > max_area:
                continue
            score = (area / (cv_img.shape[0] * cv_img.shape[1])) + _quad_ratio_score(approx) * 0.6
            if score > best_score:
                best_score = score
                best_quad = approx
            break

        if best_quad is None and cv2.contourArea(cnt) >= min_area:
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect).reshape(4, 1, 2).astype(np.int32)
            area = cv2.contourArea(box)
            if min_area <= area <= max_area:
                score = (area / (cv_img.shape[0] * cv_img.shape[1])) + _quad_ratio_score(box) * 0.6
                if score > best_score:
                    best_score = score
                    best_quad = box

    debug_cv = orig.copy()
    if best_quad is not None:
        cv2.drawContours(debug_cv, [best_quad], -1, (0, 255, 0), 3)
        for pt in best_quad.reshape(4, 2):
            cv2.circle(debug_cv, tuple(pt.astype(int)), 8, (0, 0, 255), -1)

    debug_pil = cv_to_pil(debug_cv)

    if best_quad is None:
        return None, debug_pil

    corners = best_quad.reshape(4, 2).astype("float32")
    corners[:, 0] *= scale_x
    corners[:, 1] *= scale_y
    return order_points(corners), debug_pil


# ---------------------------------------------------------------------------
# Perspective correction
# ---------------------------------------------------------------------------

def crop_by_corners(pil_img: Image.Image, corners: np.ndarray) -> Image.Image:
    """
    Simple bounding-box crop using the 4 selected corners.
    No interpolation, no perspective transform - full quality preserved.
    """
    pts = np.array(corners, dtype="float32")
    x_min = int(max(0, pts[:, 0].min()))
    y_min = int(max(0, pts[:, 1].min()))
    x_max = int(min(pil_img.width,  pts[:, 0].max()))
    y_max = int(min(pil_img.height, pts[:, 1].max()))
    return pil_img.crop((x_min, y_min, x_max, y_max))


def warp_perspective(pil_img: Image.Image, corners: np.ndarray) -> Image.Image:
    """
    Apply a four-point perspective transform so that *corners* map to a
    top-down rectangle.

    Parameters
    ----------
    pil_img : source image
    corners : ordered (4,2) float32 array  [TL, TR, BR, BL]
    """
    rect = order_points(corners)
    tl, tr, br, bl = rect

    # Compute output dimensions
    width_top    = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_w = int(max(width_top, width_bottom))

    height_left  = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_h = int(max(height_left, height_right))

    # Keep full resolution - no limit for best quality
    # Only limit if extremely large (> 6000px)
    max_dim = 6000
    if max(max_w, max_h) > max_dim:
        scale = max_dim / max(max_w, max_h)
        max_w = int(max_w * scale)
        max_h = int(max_h * scale)

    dst = np.array([
        [0,       0      ],
        [max_w-1, 0      ],
        [max_w-1, max_h-1],
        [0,       max_h-1],
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    cv_img  = pil_to_cv(pil_img)
    warped  = cv2.warpPerspective(cv_img, M, (max_w, max_h), flags=cv2.INTER_CUBIC)
    return cv_to_pil(warped)


def warp_perspective_to_a4(pil_img: Image.Image, corners: np.ndarray, dpi: int = 200) -> Image.Image:
    """Warp a selected quad directly to fixed A4 dimensions."""
    rect = order_points(corners)
    tl, tr, br, bl = rect

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    avg_w = float((width_top + width_bottom) / 2.0)

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    avg_h = float((height_left + height_right) / 2.0)

    a4_portrait = (
        int(round((21.0 / 2.54) * dpi)),
        int(round((29.7 / 2.54) * dpi)),
    )
    a4_landscape = (a4_portrait[1], a4_portrait[0])
    target_w, target_h = a4_landscape if avg_w > avg_h else a4_portrait

    dst = np.array([
        [0, 0],
        [target_w - 1, 0],
        [target_w - 1, target_h - 1],
        [0, target_h - 1],
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    cv_img = pil_to_cv(pil_img)
    warped = cv2.warpPerspective(cv_img, M, (target_w, target_h), flags=cv2.INTER_CUBIC)
    return cv_to_pil(warped)


# ---------------------------------------------------------------------------
# Enhancement filters
# ---------------------------------------------------------------------------

def enhance_image(pil_img: Image.Image, filter_type: str) -> Image.Image:
    """
    Apply a named enhancement filter to *pil_img*.

    Supported filter_type values
    ----------------------------
    "original"   – return as-is
    "grayscale"  – convert to gray
    "bw"         – high-contrast black & white (scanner look)
    "contrast"   – boost contrast & brightness
    "sharpen"    – adaptive unsharp-mask sharpening
    """
    filter_type = filter_type.lower()

    if filter_type == "original":
        return pil_img

    if filter_type == "grayscale":
        return pil_img.convert("L").convert("RGB")

    if filter_type == "bw":
        gray_cv = cv2.cvtColor(pil_to_cv(pil_img), cv2.COLOR_BGR2GRAY)
        # Adaptive threshold gives a crisp scanner look
        bw = cv2.adaptiveThreshold(
            gray_cv, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 10
        )
        return Image.fromarray(bw).convert("RGB")

    if filter_type == "contrast":
        img = ImageEnhance.Contrast(pil_img).enhance(2.0)
        img = ImageEnhance.Brightness(img).enhance(1.1)
        img = ImageEnhance.Sharpness(img).enhance(1.5)
        return img

    if filter_type == "sharpen":
        img = pil_img.filter(ImageFilter.UnsharpMask(radius=2, percent=200, threshold=3))
        return img

    return pil_img
