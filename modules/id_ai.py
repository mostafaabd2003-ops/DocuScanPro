"""
Offline YOLO-based ID/document processing pipeline.

The public API returns dictionaries so UI code can handle failures without
depending on Ultralytics or OpenCV exception types.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, TypedDict

import cv2
import numpy as np


class ProcessResult(TypedDict):
    success: bool
    image: np.ndarray | None
    confidence: float | None
    perspective_corrected: bool
    error: str | None


_model = None


def _ensure_local_runtime_cache() -> None:
    """Keep third-party runtime caches inside the app/project directory."""
    if "MPLCONFIGDIR" in os.environ:
        return
    if hasattr(sys, "_MEIPASS"):
        cache_root = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "DocuScanPro"
    else:
        cache_root = Path(__file__).resolve().parents[1] / ".cache"
    cache_dir = cache_root / "matplotlib"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)
    except Exception:
        pass


def resolve_model_path() -> Path:
    """Resolve model path in source checkout and PyInstaller bundles."""
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base_dir / "models" / "yolo_doc_v1.pt"


def get_model():
    """Lazy-load YOLO once and reuse it for future images."""
    global _model
    if _model is not None:
        return _model

    model_path = resolve_model_path()
    if not model_path.exists():
        raise FileNotFoundError(f"Model missing: {model_path}")

    try:
        _ensure_local_runtime_cache()
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("ultralytics is not installed in this Python environment") from exc

    _model = YOLO(str(model_path))
    return _model


def _load_image(image_or_path: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image_or_path, np.ndarray):
        if image_or_path.size == 0:
            raise ValueError("Image array is empty")
        if image_or_path.ndim == 2:
            return cv2.cvtColor(image_or_path, cv2.COLOR_GRAY2BGR)
        if image_or_path.ndim == 3 and image_or_path.shape[2] == 4:
            return cv2.cvtColor(image_or_path, cv2.COLOR_BGRA2BGR)
        return image_or_path.copy()

    image = cv2.imread(str(image_or_path))
    if image is None:
        raise ValueError(f"Image unreadable: {image_or_path}")
    return image


def _detection_candidates(results: list[Any], image_shape: tuple[int, ...]) -> list[dict[str, Any]]:
    img_h, img_w = image_shape[:2]
    img_area = float(max(1, img_w * img_h))
    candidates: list[dict[str, Any]] = []

    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue

        for box in boxes:
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            width = x2 - x1
            height = y2 - y1
            if width <= 0 or height <= 0:
                continue

            ratio = width / float(height)
            if not (1.20 <= ratio <= 2.20):
                continue

            area = width * height
            area_ratio = area / img_area
            if area_ratio < 0.01 or area_ratio > 0.95:
                continue

            ratio_score = 1.0 - min(1.0, abs(ratio - 1.586) / 0.70)
            score = (confidence * 0.60) + (area_ratio * 0.30) + (ratio_score * 0.10)
            candidates.append(
                {
                    "box": (x1, y1, x2, y2),
                    "confidence": confidence,
                    "ratio": ratio,
                    "area": area,
                    "score": score,
                }
            )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def _crop_with_padding(image_bgr: np.ndarray, box: tuple[int, int, int, int], pad_ratio: float = 0.025) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))
    xx1 = max(0, x1 - pad_x)
    yy1 = max(0, y1 - pad_y)
    xx2 = min(w, x2 + pad_x)
    yy2 = min(h, y2 + pad_y)
    if xx2 <= xx1 or yy2 <= yy1:
        raise ValueError("Invalid detection crop")
    return image_bgr[yy1:yy2, xx1:xx2].copy()


def order_points(pts: np.ndarray) -> np.ndarray:
    """Return four points ordered as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    diffs = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def _outer_border_points(crop_bgr: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 25, 80)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    closed = cv2.dilate(closed, np.ones((3, 3), np.uint8), iterations=1)

    h, w = closed.shape[:2]
    margin_x = max(8, int(w * 0.12))
    margin_y = max(8, int(h * 0.12))
    border_mask = np.full((h, w), 255, dtype=np.uint8)
    border_mask[margin_y : h - margin_y, margin_x : w - margin_x] = 0
    border_edges = cv2.bitwise_and(closed, border_mask)

    ys, xs = np.where(border_edges > 0)
    if len(xs) < 20:
        return None
    return np.column_stack((xs, ys)).astype(np.float32)


def _perspective_correct(crop_bgr: np.ndarray) -> np.ndarray:
    points = _outer_border_points(crop_bgr)
    if points is None:
        raise ValueError("Not enough outer border points")

    rect = cv2.minAreaRect(points)
    ordered = order_points(np.array(cv2.boxPoints(rect), dtype=np.float32))
    tl, tr, br, bl = ordered

    max_width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    max_height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    if max_width < 20 or max_height < 20:
        raise ValueError("Perspective output is too small")

    destination = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    straight = cv2.warpPerspective(crop_bgr, matrix, (max_width, max_height), flags=cv2.INTER_CUBIC)
    if straight is None or straight.size == 0:
        raise ValueError("Perspective correction failed")
    return straight


def ensure_landscape(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.shape[0] > image_bgr.shape[1]:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    return image_bgr


def enhance_id_image(image_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(8, 8))
    l_chan = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 0.8)
    return cv2.addWeighted(enhanced, 1.15, blur, -0.15, 0)


def resize_standard(image_bgr: np.ndarray, size: tuple[int, int] = (1000, 630)) -> np.ndarray:
    return cv2.resize(image_bgr, size, interpolation=cv2.INTER_CUBIC)


def process_id_image(
    image_or_path: str | Path | np.ndarray,
    confidence_threshold: float = 0.20,
    output_size: tuple[int, int] | None = (1000, 630),
) -> ProcessResult:
    """Detect, crop, straighten, and conservatively enhance an ID/document image."""
    try:
        image_bgr = _load_image(image_or_path)
        model = get_model()
        results = model.predict(source=image_bgr, conf=confidence_threshold, verbose=False)
        candidates = _detection_candidates(results, image_bgr.shape)
        if not candidates:
            return {
                "success": False,
                "image": None,
                "confidence": None,
                "perspective_corrected": False,
                "error": "No valid ID detected",
            }

        best = candidates[0]
        crop = _crop_with_padding(image_bgr, best["box"])
        perspective_corrected = True
        try:
            processed = _perspective_correct(crop)
        except Exception:
            processed = crop
            perspective_corrected = False

        processed = ensure_landscape(processed)
        if output_size is not None:
            processed = resize_standard(processed, output_size)
        processed = enhance_id_image(processed)
        return {
            "success": True,
            "image": processed,
            "confidence": float(best["confidence"]),
            "perspective_corrected": perspective_corrected,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "image": None,
            "confidence": None,
            "perspective_corrected": False,
            "error": str(exc),
        }


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline AI ID/document crop test")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("--output", default="id_ai_output.png", help="Output image path")
    return parser


def main() -> int:
    args = _build_cli().parse_args()
    result = process_id_image(args.input)
    if not result["success"] or result["image"] is None:
        print(f"[FAIL] {result['error']}")
        return 1

    cv2.imwrite(args.output, result["image"])
    print("[OK] AI ID processed")
    print(f"- confidence: {result['confidence']:.3f}")
    print(f"- perspective_corrected: {result['perspective_corrected']}")
    print(f"- output: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
