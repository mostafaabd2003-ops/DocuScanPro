"""
id_card_detector.py
Robust OpenCV-based ID card edge detection and perspective crop.

This module is designed for high-resolution images (including 4K) by:
1) Detecting on a temporary resized copy for speed.
2) Mapping detected corners back to the original image for final crop quality.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

_FACE_CASCADE = None


@dataclass
class DetectionResult:
    """Container for detection outputs."""

    found: bool
    corners_original: Optional[np.ndarray] = None   # (4,2) float32 in original image space
    preview_image: Optional[np.ndarray] = None      # BGR image with drawn corners
    cropped_image: Optional[np.ndarray] = None      # BGR perspective-corrected crop
    message: str = ""


def order_points(pts: np.ndarray) -> np.ndarray:
    """Return points ordered as TL, TR, BR, BL."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def resize_for_detection(image: np.ndarray, max_side: int = 1400) -> Tuple[np.ndarray, float, float]:
    """
    Resize only for detection speed.

    Returns
    -------
    resized : np.ndarray
    scale_x : float  (original_x = resized_x * scale_x)
    scale_y : float  (original_y = resized_y * scale_y)
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image.copy(), 1.0, 1.0

    scale = max_side / float(max(h, w))
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    scale_x = w / float(new_w)
    scale_y = h / float(new_h)
    return resized, scale_x, scale_y


def preprocess_for_edges(image_bgr: np.ndarray, blur_kernel: int = 5) -> np.ndarray:
    """Convert to grayscale and apply Gaussian blur."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def auto_canny(gray_blurred: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """
    Auto Canny based on median intensity.

    lower = (1 - sigma) * median
    upper = (1 + sigma) * median
    """
    v = float(np.median(gray_blurred))
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))

    if lower == upper:
        # Fallback bounds when image has very narrow intensity distribution.
        lower = max(0, int(v * 0.5))
        upper = min(255, int(v * 1.5))

    return cv2.Canny(gray_blurred, lower, upper)


def morph_close_edges(edges: np.ndarray, kernel_size: int = 5, iterations: int = 1) -> np.ndarray:
    """Apply dilation then erosion to close small gaps in edges."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    dilated = cv2.dilate(edges, k, iterations=iterations)
    return cv2.erode(dilated, k, iterations=iterations)


def quad_aspect_ratio(quad_4x2: np.ndarray) -> float:
    """Compute rectangle-like width/height ratio (always >= 1)."""
    q = order_points(quad_4x2.astype("float32"))
    tl, tr, br, bl = q

    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0

    if height <= 0:
        return 999.0
    ratio = width / height
    return ratio if ratio >= 1.0 else (1.0 / ratio)


def quad_rectangularity_score(quad_4x2: np.ndarray) -> float:
    """Return score in [0,1] based on corner angles close to 90 degrees."""
    q = order_points(quad_4x2.astype("float32"))
    penalties = []
    for i in range(4):
        p0 = q[(i - 1) % 4]
        p1 = q[i]
        p2 = q[(i + 1) % 4]
        v1 = p0 - p1
        v2 = p2 - p1
        n = np.linalg.norm(v1) * np.linalg.norm(v2)
        if n <= 1e-6:
            penalties.append(1.0)
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))
        angle = float(np.degrees(np.arccos(cos_a)))
        penalties.append(min(1.0, abs(angle - 90.0) / 45.0))
    return max(0.0, 1.0 - (sum(penalties) / 4.0))


def is_border_touching_quad(
    quad_4x2: np.ndarray,
    width: int,
    height: int,
    area_ratio: float,
    margin_ratio: float = 0.03,
    near_corner_threshold: int = 3,
) -> bool:
    """Reject quads that hug the image frame (common false positives in high-res photos)."""
    mx = margin_ratio * width
    my = margin_ratio * height
    pts = quad_4x2.reshape(4, 2).astype("float32")
    near = 0
    for x, y in pts:
        if x <= mx or x >= (width - mx) or y <= my or y >= (height - my):
            near += 1
    # For smaller/medium candidates, allow border proximity.
    # For very large candidates, many near-border corners likely means full-frame false positive.
    if area_ratio < 0.35:
        return False
    return near >= near_corner_threshold


def find_id_quad(
    edges: np.ndarray,
    image_shape: Tuple[int, int, int],
    aspect_min: float = 1.3,
    aspect_max: float = 1.8,
    min_area_ratio: float = 0.015,
    max_area_ratio: float = 0.75,
    top_k: int = 40,
    border_margin_ratio: float = 0.03,
    border_near_corner_threshold: int = 3,
) -> Optional[np.ndarray]:
    """
    Find the best 4-corner contour matching ID card geometry.

    Returns quad in resized-image coordinates as shape (4,2) float32.
    """
    h, w = image_shape[:2]
    image_area = float(h * w)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:top_k]

    best_quad = None
    best_score = -1.0

    for cnt in contours:
        cnt_area = cv2.contourArea(cnt)
        area_ratio = cnt_area / image_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue

        peri = cv2.arcLength(cnt, True)
        for eps_factor in (0.015, 0.02, 0.025, 0.03, 0.04):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) != 4:
                continue
            if not cv2.isContourConvex(approx):
                continue

            quad = approx.reshape(4, 2).astype("float32")
            if is_border_touching_quad(
                quad,
                w,
                h,
                area_ratio=area_ratio,
                margin_ratio=border_margin_ratio,
                near_corner_threshold=border_near_corner_threshold,
            ):
                continue

            ratio = quad_aspect_ratio(quad)
            if not (aspect_min <= ratio <= aspect_max):
                continue

            # Score by closeness to ID ratio, rectangularity, and moderate area.
            ratio_score = 1.0 - min(1.0, abs(ratio - 1.585))
            rect_score = quad_rectangularity_score(quad)
            area_score = 1.0 - min(1.0, abs(area_ratio - 0.18) / 0.25)
            score = (ratio_score * 0.45) + (rect_score * 0.35) + (area_score * 0.20)

            if score > best_score:
                best_score = score
                best_quad = quad
            break

    return best_quad


def _quad_bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Compute IoU between axis-aligned bounding boxes of two quads."""
    ax1, ay1 = np.min(a[:, 0]), np.min(a[:, 1])
    ax2, ay2 = np.max(a[:, 0]), np.max(a[:, 1])
    bx1, by1 = np.min(b[:, 0]), np.min(b[:, 1])
    bx2, by2 = np.max(b[:, 0]), np.max(b[:, 1])

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    if union <= 1e-6:
        return 0.0
    return float(inter / union)


def find_id_quads(
    edges: np.ndarray,
    image_shape: Tuple[int, int, int],
    aspect_min: float = 1.3,
    aspect_max: float = 1.8,
    min_area_ratio: float = 0.015,
    max_area_ratio: float = 0.75,
    top_k: int = 120,
    border_margin_ratio: float = 0.03,
    border_near_corner_threshold: int = 3,
    max_results: int = 8,
    dedupe_iou: float = 0.35,
) -> list[np.ndarray]:
    """Find multiple candidate ID quads ranked by score."""
    h, w = image_shape[:2]
    image_area = float(h * w)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:top_k]

    scored: list[tuple[float, np.ndarray]] = []
    for cnt in contours:
        cnt_area = cv2.contourArea(cnt)
        area_ratio = cnt_area / image_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue

        peri = cv2.arcLength(cnt, True)
        for eps_factor in (0.012, 0.015, 0.02, 0.025, 0.03, 0.04):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) != 4:
                continue
            if not cv2.isContourConvex(approx):
                continue

            quad = approx.reshape(4, 2).astype("float32")
            if is_border_touching_quad(
                quad,
                w,
                h,
                area_ratio=area_ratio,
                margin_ratio=border_margin_ratio,
                near_corner_threshold=border_near_corner_threshold,
            ):
                continue

            ratio = quad_aspect_ratio(quad)
            if not (aspect_min <= ratio <= aspect_max):
                continue

            ratio_score = 1.0 - min(1.0, abs(ratio - 1.585))
            rect_score = quad_rectangularity_score(quad)
            area_score = 1.0 - min(1.0, abs(area_ratio - 0.18) / 0.25)
            score = (ratio_score * 0.45) + (rect_score * 0.35) + (area_score * 0.20)
            scored.append((score, quad))
            break

    if not scored:
        return []

    scored.sort(key=lambda x: x[0], reverse=True)

    selected: list[np.ndarray] = []
    for _, quad in scored:
        if any(_quad_bbox_iou(quad, prev) >= dedupe_iou for prev in selected):
            continue
        selected.append(quad)
        if len(selected) >= max_results:
            break

    return selected


def perspective_crop(image_bgr: np.ndarray, quad_4x2: np.ndarray) -> np.ndarray:
    """Apply 4-point perspective transform and return straightened crop."""
    rect = order_points(quad_4x2.astype("float32"))
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = int(round(max(width_a, width_b)))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = int(round(max(height_a, height_b)))

    max_w = max(1, max_w)
    max_h = max(1, max_h)

    dst = np.array([
        [0, 0],
        [max_w - 1, 0],
        [max_w - 1, max_h - 1],
        [0, max_h - 1],
    ], dtype="float32")

    m = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image_bgr, m, (max_w, max_h), flags=cv2.INTER_CUBIC)


def draw_quad_preview(image_bgr: np.ndarray, quad_4x2: np.ndarray) -> np.ndarray:
    """Draw contour and corner points for visual validation."""
    out = image_bgr.copy()
    q = order_points(quad_4x2.astype("float32")).astype(int)
    cv2.polylines(out, [q.reshape(-1, 1, 2)], True, (0, 255, 0), 3)
    for i, (x, y) in enumerate(q):
        cv2.circle(out, (int(x), int(y)), 8, (0, 0, 255), -1)
        cv2.putText(out, str(i + 1), (int(x) + 8, int(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return out


def _map_quad_from_rotated_clockwise_to_original(quad_rot: np.ndarray, original_h: int) -> np.ndarray:
        """
        Map quad points from a 90deg clockwise-rotated image back to original image.

        Rotation relation (original -> rotated CW):
            x_rot = original_h - 1 - y_orig
            y_rot = x_orig

        Inverse (rotated -> original):
            x_orig = y_rot
            y_orig = original_h - 1 - x_rot
        """
        q = quad_rot.reshape(4, 2).astype("float32")
        out = np.zeros_like(q)
        out[:, 0] = q[:, 1]
        out[:, 1] = (original_h - 1) - q[:, 0]
        return out


def _get_face_cascade():
    """Lazy-load OpenCV Haar face detector (ships with OpenCV data files)."""
    global _FACE_CASCADE
    if _FACE_CASCADE is not None:
        return _FACE_CASCADE
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        _FACE_CASCADE = cascade if not cascade.empty() else None
    except Exception:
        _FACE_CASCADE = None
    return _FACE_CASCADE


def _face_score(image_bgr: np.ndarray) -> float:
    """Higher score for orientations where upright face detection is stronger."""
    cascade = _get_face_cascade()
    if cascade is None:
        return 0.0

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(20, 20),
    )
    if len(faces) == 0:
        return 0.0

    h, w = gray.shape[:2]
    img_area = float(h * w)
    largest = 0.0
    for (_, _, fw, fh) in faces:
        largest = max(largest, (fw * fh) / img_area)

    # Face presence dominates orientation choice for ID cards.
    return float(len(faces)) * 2.0 + largest * 12.0


def _text_top_score(image_bgr: np.ndarray) -> float:
    """
    Text usually occupies the upper half of upright IDs.
    Use edge density difference as a weak fallback orientation cue.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 60, 180)

    h = edges.shape[0]
    top = edges[: h // 2, :]
    bot = edges[h // 2 :, :]
    top_d = float(np.count_nonzero(top)) / max(1.0, float(top.size))
    bot_d = float(np.count_nonzero(bot)) / max(1.0, float(bot.size))
    return top_d - bot_d


def normalize_id_orientation(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Normalize orientation after perspective crop.
    Handles upside-down IDs by comparing orientation scores for 0° and 180°.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    # IDs are usually landscape; normalize geometry first.
    candidate = crop_bgr
    if candidate.shape[0] > candidate.shape[1]:
        candidate = cv2.rotate(candidate, cv2.ROTATE_90_CLOCKWISE)

    c0 = candidate
    c180 = cv2.rotate(candidate, cv2.ROTATE_180)

    # Strong face signal + weak text-top signal.
    s0 = _face_score(c0) + (_text_top_score(c0) * 20.0)
    s180 = _face_score(c180) + (_text_top_score(c180) * 20.0)

    return c0 if s0 >= s180 else c180


def detect_id_card(
    image_bgr: np.ndarray,
    max_detect_side: int = 1400,
    aspect_range: Tuple[float, float] = (1.3, 1.8),
) -> DetectionResult:
    """
    Full pipeline:
      1) Resize for detection
      2) Gray + Blur
      3) Auto Canny
      4) Morphological close
      5) Contour/quad detection
      6) Fallback with adaptive threshold if needed
      7) Perspective crop on ORIGINAL image
    """
    original = image_bgr.copy()
    original_h, original_w = original.shape[:2]

    # For portrait photos, detect on a landscape-rotated copy first.
    # This stabilizes contour ranking and makes ID geometry constraints more reliable.
    detect_base = original
    rotated_for_detection = False
    if original_h > original_w:
        detect_base = cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)
        rotated_for_detection = True

    resized, scale_x, scale_y = resize_for_detection(detect_base, max_side=max_detect_side)

    # Primary edge pipeline
    gray_blur = preprocess_for_edges(resized)
    edges = auto_canny(gray_blur)
    edges_closed = morph_close_edges(edges, kernel_size=5, iterations=1)

    quad = find_id_quad(
        edges_closed,
        resized.shape,
        aspect_min=aspect_range[0],
        aspect_max=aspect_range[1],
        max_area_ratio=0.75,
        border_margin_ratio=0.03,
        border_near_corner_threshold=3,
    )

    # Fallback pipeline: adaptive threshold + auto canny
    if quad is None:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        adap = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2,
        )
        adap_blur = cv2.GaussianBlur(adap, (5, 5), 0)
        edges2 = auto_canny(adap_blur)
        edges2_closed = morph_close_edges(edges2, kernel_size=5, iterations=1)

        quad = find_id_quad(
            edges2_closed,
            resized.shape,
            aspect_min=aspect_range[0],
            aspect_max=aspect_range[1],
            max_area_ratio=0.75,
            border_margin_ratio=0.03,
            border_near_corner_threshold=3,
        )

    # Relaxed pass for portrait/close-up images where the ID can occupy a large area
    # and may touch image borders.
    if quad is None:
        quad = find_id_quad(
            edges_closed,
            resized.shape,
            aspect_min=max(1.15, aspect_range[0] - 0.15),
            aspect_max=min(2.20, aspect_range[1] + 0.30),
            min_area_ratio=0.01,
            max_area_ratio=0.93,
            top_k=80,
            border_margin_ratio=0.015,
            border_near_corner_threshold=4,
        )

    if quad is None:
        quad = find_id_quad(
            edges2_closed,
            resized.shape,
            aspect_min=max(1.15, aspect_range[0] - 0.15),
            aspect_max=min(2.20, aspect_range[1] + 0.30),
            min_area_ratio=0.01,
            max_area_ratio=0.93,
            top_k=80,
            border_margin_ratio=0.015,
            border_near_corner_threshold=4,
        )

    if quad is None:
        return DetectionResult(found=False, message="ID card boundary not detected")

    # Map corners back to full-resolution coordinates of detection base image
    quad_base = quad.copy()
    quad_base[:, 0] *= scale_x
    quad_base[:, 1] *= scale_y

    # If detection ran on a rotated image, map corners back to original orientation
    if rotated_for_detection:
        quad_orig = _map_quad_from_rotated_clockwise_to_original(quad_base, original_h)
    else:
        quad_orig = quad_base

    cropped = perspective_crop(original, quad_orig)
    cropped = normalize_id_orientation(cropped)
    preview = draw_quad_preview(original, quad_orig)

    return DetectionResult(
        found=True,
        corners_original=order_points(quad_orig),
        preview_image=preview,
        cropped_image=cropped,
        message="ID card detected",
    )


def detect_id_cards(
    image_bgr: np.ndarray,
    max_detect_side: int = 1400,
    aspect_range: Tuple[float, float] = (1.3, 1.8),
    max_cards: int = 8,
) -> list[np.ndarray]:
    """Detect and crop multiple ID cards from one image."""
    original = image_bgr.copy()
    original_h, original_w = original.shape[:2]

    detect_base = original
    rotated_for_detection = False
    if original_h > original_w:
        detect_base = cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)
        rotated_for_detection = True

    resized, scale_x, scale_y = resize_for_detection(detect_base, max_side=max_detect_side)

    gray_blur = preprocess_for_edges(resized)
    edges = auto_canny(gray_blur)
    edges_closed = morph_close_edges(edges, kernel_size=5, iterations=1)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    adap = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )
    adap_blur = cv2.GaussianBlur(adap, (5, 5), 0)
    edges2 = auto_canny(adap_blur)
    edges2_closed = morph_close_edges(edges2, kernel_size=5, iterations=1)

    passes = [
        dict(edges=edges_closed, aspect_min=aspect_range[0], aspect_max=aspect_range[1], min_area_ratio=0.012, max_area_ratio=0.90, top_k=140, border_margin_ratio=0.02, border_near_corner_threshold=4),
        dict(edges=edges2_closed, aspect_min=aspect_range[0], aspect_max=aspect_range[1], min_area_ratio=0.012, max_area_ratio=0.90, top_k=140, border_margin_ratio=0.02, border_near_corner_threshold=4),
        dict(edges=edges_closed, aspect_min=max(1.12, aspect_range[0] - 0.20), aspect_max=min(2.25, aspect_range[1] + 0.35), min_area_ratio=0.008, max_area_ratio=0.95, top_k=180, border_margin_ratio=0.01, border_near_corner_threshold=4),
        dict(edges=edges2_closed, aspect_min=max(1.12, aspect_range[0] - 0.20), aspect_max=min(2.25, aspect_range[1] + 0.35), min_area_ratio=0.008, max_area_ratio=0.95, top_k=180, border_margin_ratio=0.01, border_near_corner_threshold=4),
    ]

    quads_base: list[np.ndarray] = []
    for cfg in passes:
        found = find_id_quads(
            cfg["edges"],
            resized.shape,
            aspect_min=cfg["aspect_min"],
            aspect_max=cfg["aspect_max"],
            min_area_ratio=cfg["min_area_ratio"],
            max_area_ratio=cfg["max_area_ratio"],
            top_k=cfg["top_k"],
            border_margin_ratio=cfg["border_margin_ratio"],
            border_near_corner_threshold=cfg["border_near_corner_threshold"],
            max_results=max_cards,
            dedupe_iou=0.35,
        )
        for q in found:
            q_base = q.copy()
            q_base[:, 0] *= scale_x
            q_base[:, 1] *= scale_y
            if any(_quad_bbox_iou(q_base, existing) >= 0.35 for existing in quads_base):
                continue
            quads_base.append(q_base)
            if len(quads_base) >= max_cards:
                break
        if len(quads_base) >= max_cards:
            break

    if not quads_base:
        single = detect_id_card(
            image_bgr,
            max_detect_side=max_detect_side,
            aspect_range=aspect_range,
        )
        if single.found and single.cropped_image is not None:
            return [single.cropped_image]
        return []

    quads_orig: list[np.ndarray] = []
    for qb in quads_base:
        if rotated_for_detection:
            qo = _map_quad_from_rotated_clockwise_to_original(qb, original_h)
        else:
            qo = qb
        quads_orig.append(order_points(qo))

    quads_orig.sort(key=lambda q: (float(np.min(q[:, 1])), float(np.min(q[:, 0]))))

    crops: list[np.ndarray] = []
    for qo in quads_orig:
        crop = perspective_crop(original, qo)
        crop = normalize_id_orientation(crop)
        if crop is not None and crop.size > 0:
            crops.append(crop)
    return crops


def process_image_file(
    input_path: str,
    output_crop_path: Optional[str] = None,
    output_preview_path: Optional[str] = None,
    max_detect_side: int = 1400,
    aspect_min: float = 1.3,
    aspect_max: float = 1.8,
) -> DetectionResult:
    """High-level file API."""
    image = cv2.imread(input_path)
    if image is None:
        return DetectionResult(found=False, message=f"Could not read image: {input_path}")

    result = detect_id_card(
        image,
        max_detect_side=max_detect_side,
        aspect_range=(aspect_min, aspect_max),
    )

    if result.found:
        if output_crop_path:
            cv2.imwrite(output_crop_path, result.cropped_image)
        if output_preview_path:
            cv2.imwrite(output_preview_path, result.preview_image)

    return result


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect and crop ID cards using OpenCV")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("--crop-out", default="id_crop.jpg", help="Path for cropped ID output")
    parser.add_argument("--preview-out", default="id_preview.jpg", help="Path for preview output")
    parser.add_argument("--max-side", type=int, default=1400, help="Max side for detection resize")
    parser.add_argument("--aspect-min", type=float, default=1.3, help="Minimum acceptable aspect ratio")
    parser.add_argument("--aspect-max", type=float, default=1.8, help="Maximum acceptable aspect ratio")
    return parser


def main() -> int:
    parser = _build_cli()
    args = parser.parse_args()

    result = process_image_file(
        input_path=args.input,
        output_crop_path=args.crop_out,
        output_preview_path=args.preview_out,
        max_detect_side=args.max_side,
        aspect_min=args.aspect_min,
        aspect_max=args.aspect_max,
    )

    if not result.found:
        print(f"[FAIL] {result.message}")
        return 1

    print("[OK] ID card detected")
    print(f"- crop: {Path(args.crop_out).resolve()}")
    print(f"- preview: {Path(args.preview_out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
