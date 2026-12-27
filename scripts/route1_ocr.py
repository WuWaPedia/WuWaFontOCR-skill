#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WuWaFontOCR Route 1: RapidOCR Detection + Perspective Rectification +
Conservative UI Filtering + Upstream Template Matching + Graceful Fallback.

Wraps `upstream/scripts/wuwa_font.py` cleanly without duplicating its core
template builder / DP segmenter / matcher.

CLI:
  python src/route1_ocr.py decode <IMAGE> --out <OUT_DIR>
      [--detect auto|ocr|none] [--filter-ui auto|off]
      [--font auto|ID] [--save-debug]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError as _imp_err:
    raise SystemExit(
        f"缺少依赖 ({_imp_err})，请安装 requirements.txt 或改用 scripts/wuwa_font.py。"
    ) from _imp_err

# ----------------------------------------------------------------------------
# Import sibling or upstream wuwa_font cleanly
# ----------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
UPSTREAM_SCRIPTS = REPO_ROOT / "upstream" / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if UPSTREAM_SCRIPTS.exists() and str(UPSTREAM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SCRIPTS))

import lattice_schema as ls  # noqa: E402
try:
    from rapidocr_onnxruntime import RapidOCR  # noqa: E402
except ImportError as _imp_err:
    raise SystemExit(
        f"缺少 rapidocr-onnxruntime ({_imp_err})，请运行：pip install -r \"{REPO_ROOT / 'requirements.txt'}\""
    ) from _imp_err

if TYPE_CHECKING:
    import wuwa_font as wf


# ----------------------------------------------------------------------------
# Constants & Tuning Parameters
# ----------------------------------------------------------------------------
DET_THRESH_MAIN = 0.28
DET_BOX_THRESH_MAIN = 0.32
DET_UNCLIP_RATIO = 1.75
DET_SCORE_MODE = "slow"       # polygon-interior mean score; much better for tilted text
DET_MAX_SIDE_LEN = 2560

DET_THRESH_RESCUE = 0.22
DET_BOX_THRESH_RESCUE = 0.25

# Route 2.5 optional low-contrast strong-CLAHE & 2x tiled micro-text rescue params
DET_THRESH_STRONG_CLAHE = 0.20
DET_BOX_THRESH_STRONG_CLAHE = 0.24
STRONG_CLAHE_CLIP_LIMIT = 5.5
STRONG_CLAHE_MAX_NEW_BOXES = 16

MICRO_TEXT_MIN_RAW_SIDE = 4.5
MICRO_TEXT_MIN_RAW_AREA = 40.0
MICRO_TEXT_MAX_SCALE = 6.0
MICRO_TEXT_MAX_OUT_W = 8192
MICRO_TEXT_TIME_BUDGET_SEC = 4.0
MICRO_TEXT_MAX_NEW_BOXES = 24

# Rectification padding (fraction of local box height; kept modest since DBNet
# already expands polygons via unclip_ratio=1.75)
PAD_Y_FRAC = 0.06
PAD_X_FRAC = 0.08
MIN_RAW_BOX_SIDE = 9.0
MIN_RAW_BOX_AREA = 100.0
TARGET_MIN_STRIP_H = 52.0     # upscale small game text strips to ~52px glyph height
TARGET_MAX_STRIP_H = 160.0    # cap huge closeup strips for speed

# UI filtering thresholds (conservative to guarantee zero false drops of WuWa fonts)
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
ALNUM_OR_GREEK_RE = re.compile(r"[A-Za-z0-9\u0370-\u03ff\u2202\U0001d44b]")
HUD_META_RE = re.compile(
    r"(?i)(\b(?:uid|user\s*id|lv\.?\s*\d|hp\b|atk\b|def\b|fps\b|ping\b|ver\.?\s*\d)\b|\d+\s*ms\b|https?://|www\.)"
)

UI_CJK_MIN_SCORE_MULTI = 0.78
UI_CJK_MIN_SCORE_SINGLE = 0.85
UI_LATIN_CHECK_SCORE = 0.85
UI_LATIN_MIN_LEN = 3
UI_WUWA_GUARD_MEAN = 0.80     # if WuWa template mean >= 0.80 (with wiki chars), keep as WuWa

# Performance & complexity guards
DP_MAX_RUNS = 85              # guard O(|B|^2) DP against dense dot-matrix / pseudo-script explosions
DECODE_TIME_BUDGET_SEC = 10.0 # hard decode-loop budget so dense pseudo-scripts finish in ~12-15s

# Module-level cached engines for fast repeated / batch calls
_CACHED_OCR: Optional[RapidOCR] = None
_CACHED_META: Optional[Dict[str, Any]] = None
_CACHED_MATCHER: Optional[wf.Matcher] = None


def get_ocr_engine() -> RapidOCR:
    global _CACHED_OCR
    if _CACHED_OCR is None:
        _CACHED_OCR = RapidOCR(
            intra_op_num_threads=4,
            inter_op_num_threads=1,
            use_cls=False,
            det_thresh=DET_THRESH_MAIN,
            det_box_thresh=DET_BOX_THRESH_MAIN,
            det_unclip_ratio=DET_UNCLIP_RATIO,
            det_use_dilation=True,
            det_score_mode=DET_SCORE_MODE,
            max_side_len=DET_MAX_SIDE_LEN,
            min_side_len=30,
        )
    return _CACHED_OCR


def get_wuwa_matcher() -> Tuple[Dict[str, Any], wf.Matcher]:
    import wuwa_font as wf

    global _CACHED_META, _CACHED_MATCHER
    if _CACHED_META is None or _CACHED_MATCHER is None:
        _CACHED_META = wf.load_meta()
        entries, masks = wf.build_templates(_CACHED_META, force=False)
        _CACHED_MATCHER = wf.Matcher(entries, masks)
    return _CACHED_META, _CACHED_MATCHER


# ----------------------------------------------------------------------------
# Geometry Helpers: Quad Ordering, Merging, IoU, Padding, Perspective Warp
# ----------------------------------------------------------------------------
def _poly_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def order_quad_points(quad: Any) -> Optional[np.ndarray]:
    """
    Robustly order 4 polygon vertices as (TL, TR, BR, BL) at ANY rotation angle
    (including steep tilts >= 45 deg where naive x+y/x-y heuristics break).
    Returns float32 array of shape (4, 2) or None if degenerate.
    """
    pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        if pts.shape[0] < 3:
            return None
        rect = cv2.minAreaRect(pts)
        pts = cv2.boxPoints(rect).astype(np.float32)

    if _poly_area(pts) < 4.0:
        return None

    # Sort clockwise around centroid (in image coords where +y points downward,
    # ascending atan2(y - cy, x - cx) walks clockwise).
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cw = pts[np.argsort(angles)]

    # Measure edge vectors and lengths in clockwise order: e_k = cw[k+1] - cw[k]
    edges = np.array([cw[(k + 1) % 4] - cw[k] for k in range(4)], dtype=np.float32)
    lens = np.linalg.norm(edges, axis=1)
    pair0 = float(lens[0] + lens[2])
    pair1 = float(lens[1] + lens[3])

    if max(pair0, pair1) > 1.20 * max(1e-3, min(pair0, pair1)):
        # Elongated box: pick the longer opposite-edge pair as (top, bottom), EXCEPT when
        # the longer pair is nearly vertical and only moderately taller than wide (<=2.6x)
        # — e.g. a tall narrow upright single digit '1' or 'I' should stay upright rather
        # than being rotated 90 degrees onto its side!
        long_pair = (0, 2) if pair0 >= pair1 else (1, 3)
        short_pair = (1, 3) if pair0 >= pair1 else (0, 2)
        long_len = max(pair0, pair1)
        short_len = max(1e-3, min(pair0, pair1))
        e_long = edges[long_pair[0]]
        is_nearly_vertical = abs(e_long[1]) > 2.0 * abs(e_long[0])
        if is_nearly_vertical and (long_len / short_len) <= 2.6:
            cand_starts = short_pair
        else:
            cand_starts = long_pair
        # Between the two 180-deg alternatives, pick the one whose top edge points
        # left-to-right (dx > 0); if nearly vertical, prefer upward/downward stably.
        best_k = cand_starts[0]
        v0 = edges[cand_starts[0]]
        v1 = edges[cand_starts[1]]
        if abs(v0[0]) > 1e-2 or abs(v1[0]) > 1e-2:
            best_k = cand_starts[0] if v0[0] >= v1[0] else cand_starts[1]
        else:
            best_k = cand_starts[0] if v0[1] <= v1[1] else cand_starts[1]
    else:
        # Nearly square box: choose edge pointing most rightward (+x) as TL->TR
        unit_x = edges[:, 0] / np.maximum(lens, 1e-6)
        best_k = int(np.argmax(unit_x))

    ordered = np.array([cw[(best_k + i) % 4] for i in range(4)], dtype=np.float32)
    return ordered


def quad_to_bbox(quad: np.ndarray, img_w: int, img_h: int) -> List[int]:
    xs = quad[:, 0]
    ys = quad[:, 1]
    x0 = max(0, min(img_w - 1, int(math.floor(float(xs.min())))))
    y0 = max(0, min(img_h - 1, int(math.floor(float(ys.min())))))
    x1 = max(x0 + 1, min(img_w, int(math.ceil(float(xs.max())))))
    y1 = max(y0 + 1, min(img_h, int(math.ceil(float(ys.max())))))
    return [x0, y0, x1 - x0, y1 - y0]


def quad_axes(quad: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Return unit reading vector u, downward normal v, avg width, avg height."""
    tl, tr, br, bl = quad
    u_vec = (tr - tl) + (br - bl)
    u_len = float(np.linalg.norm(u_vec))
    u = u_vec / max(u_len, 1e-6)
    v = np.array([-u[1], u[0]], dtype=np.float32)
    if float(np.dot(v, (bl - tl) + (br - tr))) < 0:
        v = -v
    w = 0.5 * (float(np.linalg.norm(tr - tl)) + float(np.linalg.norm(br - bl)))
    h = 0.5 * (float(np.linalg.norm(bl - tl)) + float(np.linalg.norm(br - tr)))
    return u, v, w, h


def _aabb_iou(b1: List[int], b2: List[int]) -> float:
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[0] + b1[2], b2[0] + b2[2])
    y1 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    a1 = max(1, b1[2] * b1[3])
    a2 = max(1, b2[2] * b2[3])
    return float(inter) / float(a1 + a2 - inter)


def polygon_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    """Exact convex quad IoU via OpenCV intersectConvexConvex (fast)."""
    x0_1, y0_1 = q1[:, 0].min(), q1[:, 1].min()
    x1_1, y1_1 = q1[:, 0].max(), q1[:, 1].max()
    x0_2, y0_2 = q2[:, 0].min(), q2[:, 1].min()
    x1_2, y1_2 = q2[:, 0].max(), q2[:, 1].max()
    if x1_1 <= x0_2 or x1_2 <= x0_1 or y1_1 <= y0_2 or y1_2 <= y0_1:
        return 0.0
    a1 = _poly_area(q1)
    a2 = _poly_area(q2)
    if a1 <= 1e-3 or a2 <= 1e-3:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(q1.astype(np.float32), q2.astype(np.float32))
    except Exception:
        inter = 0.0
    if inter <= 0.0:
        return 0.0
    return float(inter) / float(max(1e-6, a1 + a2 - inter))


def _quad_containment(q_inner: np.ndarray, q_outer: np.ndarray) -> float:
    """Fraction of convex quad `q_inner` area lying inside `q_outer`."""
    x0_1, y0_1 = q_inner[:, 0].min(), q_inner[:, 1].min()
    x1_1, y1_1 = q_inner[:, 0].max(), q_inner[:, 1].max()
    x0_2, y0_2 = q_outer[:, 0].min(), q_outer[:, 1].min()
    x1_2, y1_2 = q_outer[:, 0].max(), q_outer[:, 1].max()
    if x1_1 <= x0_2 or x1_2 <= x0_1 or y1_1 <= y0_2 or y1_2 <= y0_1:
        return 0.0
    a_in = _poly_area(q_inner)
    if a_in <= 1e-3:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(q_inner.astype(np.float32), q_outer.astype(np.float32))
    except Exception:
        inter = 0.0
    return float(max(0.0, inter)) / float(a_in)


def _bbox_to_quad(bbox: List[int]) -> np.ndarray:
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return np.array(
        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        dtype=np.float32,
    )


def _sharpen_micro_text(bgr: np.ndarray) -> np.ndarray:
    """Mild unsharp mask bounded by the original 3x3 neighbourhood."""
    blur = cv2.GaussianBlur(bgr, (0, 0), 0.8)
    sharp = cv2.addWeighted(bgr, 1.40, blur, -0.40, 0)
    return cv2.max(cv2.erode(bgr, None), cv2.min(cv2.dilate(bgr, None), sharp))


def pad_and_rectify_quad(
    img_bgr: np.ndarray,
    quad: np.ndarray,
    pad_x_frac: float = PAD_X_FRAC,
    pad_y_frac: float = PAD_Y_FRAC,
    pad_x_max: float = 14.0,
    pad_y_max: float = 10.0,
    min_raw_side: float = MIN_RAW_BOX_SIDE,
    min_raw_area: float = MIN_RAW_BOX_AREA,
    max_scale: float = 4.0,
    max_out_w: int = 4096,
    preserve_portrait: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Stage 2: Expand quad slightly along its local axes before perspective warp
    so glyphs never touch crop edges and upstream's 2px border-median estimator
    sees clean background. Uses BORDER_REPLICATE and smooth upscaling for small text.
    """
    # order_quad_points normally makes the long edge the reading axis. Undo
    # that choice for steep signs before deciding which dimension to scale.
    if preserve_portrait:
        dx, dy = quad[1] - quad[0]
        if abs(dy) > 2 * abs(dx) and np.hypot(dx, dy) > 1.45 * np.linalg.norm(quad[2] - quad[1]):
            quad = np.roll(quad, 1 if dy > 0 else -1, axis=0)
    tl, tr, br, bl = quad.astype(np.float32)

    u_top = tr - tl
    u_bot = br - bl
    v_left = bl - tl
    v_right = br - tr

    w_top = float(np.linalg.norm(u_top))
    w_bot = float(np.linalg.norm(u_bot))
    h_left = float(np.linalg.norm(v_left))
    h_right = float(np.linalg.norm(v_right))

    raw_w = max(w_top, w_bot)
    raw_h = max(h_left, h_right)
    if min(raw_w, raw_h) < min_raw_side or (raw_w * raw_h) < min_raw_area:
        return None

    u_top_n = u_top / max(w_top, 1e-6)
    u_bot_n = u_bot / max(w_bot, 1e-6)
    v_left_n = v_left / max(h_left, 1e-6)
    v_right_n = v_right / max(h_right, 1e-6)

    avg_h = 0.5 * (h_left + h_right)
    portrait = preserve_portrait and raw_h > 1.45 * raw_w
    if portrait:
        avg_h = 0.5 * (w_top + w_bot)
    pad_y = float(np.clip(pad_y_frac * avg_h, 2.0, pad_y_max))
    pad_x = float(np.clip(pad_x_frac * avg_h, 3.0, pad_x_max))
    if portrait:
        pad_x, pad_y = pad_y, pad_x

    p_tl = tl - pad_x * u_top_n - pad_y * v_left_n
    p_tr = tr + pad_x * u_top_n - pad_y * v_right_n
    p_br = br + pad_x * u_bot_n + pad_y * v_right_n
    p_bl = bl - pad_x * u_bot_n + pad_y * v_left_n
    padded_quad = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)

    pw = max(float(np.linalg.norm(p_tr - p_tl)), float(np.linalg.norm(p_br - p_bl)))
    ph = max(float(np.linalg.norm(p_bl - p_tl)), float(np.linalg.norm(p_br - p_tr)))

    # Smooth scaling so small game text reaches ~52px glyph height and huge closeups stay fast
    min_h_denom = 8.0 if min_raw_side >= MIN_RAW_BOX_SIDE else max(4.5, min_raw_side)
    if portrait:
        scale = min(float(np.clip(pw, 48, 160)) / pw, 2048.0 / ph)
        interp = cv2.INTER_CUBIC if scale >= 1 else cv2.INTER_AREA
    elif avg_h < TARGET_MIN_STRIP_H:
        scale = min(max_scale, TARGET_MIN_STRIP_H / max(min_h_denom, avg_h))
        interp = cv2.INTER_CUBIC
    elif avg_h > TARGET_MAX_STRIP_H:
        scale = TARGET_MAX_STRIP_H / avg_h
        interp = cv2.INTER_AREA
    else:
        scale = 1.0
        interp = cv2.INTER_CUBIC

    out_w = max(8, int(round(pw * scale)))
    out_h = max(8, int(round(ph * scale)))
    # Guard against extreme aspect-ratio strips
    if out_w > max_out_w:
        s_cap = float(max_out_w) / float(out_w)
        out_w = max_out_w
        out_h = max(8, int(round(out_h * s_cap)))

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(padded_quad, dst)
    M_inv = cv2.getPerspectiveTransform(dst, padded_quad)
    crop_bgr = cv2.warpPerspective(
        img_bgr,
        M,
        (out_w, out_h),
        flags=interp,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if raw_h < 14.0 and scale > 1.0:
        crop_bgr = _sharpen_micro_text(crop_bgr)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return {
        "quad": quad,
        "padded_quad": padded_quad,
        "crop_bgr": crop_bgr,
        "crop_pil": Image.fromarray(crop_rgb),
        "M": M,
        "M_inv": M_inv,
        "scale": scale,
        "raw_w": raw_w,
        "raw_h": raw_h,
    }


def map_strip_box_to_orig_quad(
    M_inv: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    strip_w: int,
    strip_h: int,
    rotated_180: bool = False,
) -> np.ndarray:
    """Map a rectangle in rectified strip coords back to original image quad."""
    if rotated_180:
        rx0, ry0 = strip_w - 1 - x1, strip_h - 1 - y1
        rx1, ry1 = strip_w - 1 - x0, strip_h - 1 - y0
        pts = np.array([[rx1, ry1], [rx0, ry1], [rx0, ry0], [rx1, ry0]], dtype=np.float32)
    else:
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    orig = cv2.perspectiveTransform(pts.reshape(1, 4, 2), M_inv).reshape(4, 2)
    return orig


# ----------------------------------------------------------------------------
# Stage 1: RapidOCR Text Detection (+ Rescue Pass + Collinear Merging)
# ----------------------------------------------------------------------------
def _run_det_pass(
    ocr: RapidOCR,
    img_bgr: np.ndarray,
    thresh: float,
    box_thresh: float,
) -> List[np.ndarray]:
    """Run detection-only RapidOCR pass without triggering RapidOCR's text_score filter."""
    post = ocr.text_det.postprocess_op
    old_thresh, old_box = post.thresh, post.box_thresh
    try:
        post.thresh = thresh
        post.box_thresh = box_thresh
        boxes, _ = ocr(img_bgr, use_det=True, use_cls=False, use_rec=False)
    finally:
        post.thresh = old_thresh
        post.box_thresh = old_box

    out: List[np.ndarray] = []
    for b in (boxes or []):
        q = order_quad_points(b)
        if q is not None:
            _, _, w, h = quad_axes(q)
            if min(w, h) >= MIN_RAW_BOX_SIDE and (w * h) >= MIN_RAW_BOX_AREA:
                out.append(q)
    return out


def _make_clahe_bgr(
    img_bgr: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _dedup_quads(quads: List[np.ndarray], iou_thr: float = 0.50) -> List[np.ndarray]:
    kept: List[np.ndarray] = []
    for q in quads:
        if any(polygon_iou(q, k) >= iou_thr for k in kept):
            continue
        kept.append(q)
    return kept


def detect_text_quads(
    ocr: RapidOCR,
    img_bgr: np.ndarray,
) -> Tuple[List[np.ndarray], Optional[str]]:
    """
    Stage 1 primary detection + rescue passes if Pass 1 finds 0 boxes.
    Returns (ordered_quads, rescue_pass_name_or_None).
    """
    quads = _run_det_pass(ocr, img_bgr, DET_THRESH_MAIN, DET_BOX_THRESH_MAIN)
    if quads:
        return _dedup_quads(quads), None

    # Rescue 2a: CLAHE contrast-enhanced (helps low-contrast/dark-on-dark game surfaces)
    clahe_bgr = _make_clahe_bgr(img_bgr)
    quads = _run_det_pass(ocr, clahe_bgr, DET_THRESH_RESCUE, DET_BOX_THRESH_RESCUE)
    if quads:
        return _dedup_quads(quads), "clahe"

    # Rescue 2b: Inverted polarity (helps glowing light-on-dark thin strokes)
    inv_bgr = 255 - img_bgr
    quads = _run_det_pass(ocr, inv_bgr, DET_THRESH_RESCUE, DET_BOX_THRESH_RESCUE)
    if quads:
        return _dedup_quads(quads), "invert"

    return [], None


def rescue_new_quads_clahe(
    ocr: RapidOCR,
    img_bgr: np.ndarray,
    existing_quads: List[np.ndarray],
) -> List[np.ndarray]:
    """
    Secondary CLAHE pass when Pass 1 found ONLY UI text (0 WuWa candidates).
    Returns only genuinely new boxes not overlapping existing UI boxes.
    """
    clahe_bgr = _make_clahe_bgr(img_bgr)
    found = _run_det_pass(ocr, clahe_bgr, DET_THRESH_RESCUE, DET_BOX_THRESH_RESCUE)
    new_quads: List[np.ndarray] = []
    for q in found:
        if any(polygon_iou(q, ex) >= 0.35 for ex in existing_quads):
            continue
        if any(polygon_iou(q, nw) >= 0.50 for nw in new_quads):
            continue
        new_quads.append(q)
    return new_quads


def rescue_new_quads_strong_clahe(
    ocr: RapidOCR,
    img_bgr: np.ndarray,
    existing_quads: List[np.ndarray],
    ui_quads: Optional[List[np.ndarray]] = None,
    max_new: int = STRONG_CLAHE_MAX_NEW_BOXES,
) -> List[np.ndarray]:
    """
    Route 2.5 low-contrast dark-paper rescue pass using strong CLAHE
    (clipLimit=5.5, tile 8x8) at thresh=0.20, box_thresh=0.24.
    Keeps only genuinely new non-overlapping quads (polygon_iou < 0.30 against both
    Pass 1 raw_quads and filtered UI quads) and caps to `max_new` prioritized by
    horizontal shape and area so latency stays bounded.
    """
    clahe_bgr = _make_clahe_bgr(
        img_bgr,
        clip_limit=STRONG_CLAHE_CLIP_LIMIT,
        tile_grid=(8, 8),
    )
    found = _run_det_pass(
        ocr,
        clahe_bgr,
        DET_THRESH_STRONG_CLAHE,
        DET_BOX_THRESH_STRONG_CLAHE,
    )
    ui_list = list(ui_quads) if ui_quads else []
    new_quads: List[np.ndarray] = []
    for q in found:
        if any(polygon_iou(q, ex) >= 0.30 for ex in existing_quads):
            continue
        if any(
            polygon_iou(q, uq) >= 0.30 or _quad_containment(q, uq) >= 0.65
            for uq in ui_list
        ):
            continue
        if any(polygon_iou(q, nw) >= 0.50 for nw in new_quads):
            continue
        new_quads.append(q)

    if len(new_quads) > max_new:
        def _rescue_prio(q: np.ndarray) -> Tuple[int, float]:
            _, _, w, h = quad_axes(q)
            return (1 if w >= h * 1.15 else 0, w * h)
        new_quads.sort(key=_rescue_prio, reverse=True)
        new_quads = new_quads[:max_new]
    return new_quads


def _can_merge_tiled_collinear(q1: np.ndarray, q2: np.ndarray) -> bool:
    """
    Collinear fragment merger for 2x tiled micro-text rescue:
    Accepts everything `_can_merge_collinear` accepts PLUS arbitrary along-baseline
    overlap across overlapping tile seams (where tile overlap can be >> 0.65 * h_min),
    and moderately wider word gaps for strictly aligned short micro-text lines.
    """
    if _can_merge_collinear(q1, q2):
        return True

    u1, v1, _w1, h1 = quad_axes(q1)
    u2, v2, _w2, h2 = quad_axes(q2)
    cos_ang = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    if cos_ang < math.cos(math.radians(6.0)):
        return False

    h_min = max(1.0, min(h1, h2))
    h_max = max(h1, h2)
    if (h_max / h_min) > 1.48:
        return False

    u = u1 + u2
    u /= max(float(np.linalg.norm(u)), 1e-6)
    v = np.array([-u[1], u[0]], dtype=np.float32)
    if float(np.dot(v, v1)) < 0:
        v = -v

    c1 = q1.mean(axis=0)
    c2 = q2.mean(axis=0)
    perp_dist = abs(float(np.dot(c2 - c1, v)))
    if perp_dist > 0.38 * h_min:
        return False

    t1 = q1 @ v
    t2 = q2 @ v
    t_ov = min(float(t1.max()), float(t2.max())) - max(float(t1.min()), float(t2.min()))
    if t_ov < 0.52 * h_min:
        return False

    s1 = q1 @ u
    s2 = q2 @ u
    s1_min, s1_max = float(s1.min()), float(s1.max())
    s2_min, s2_max = float(s2.min()), float(s2.max())
    gap = (s2_min - s1_max) if s1_min <= s2_min else (s1_min - s2_max)

    # Arbitrary overlap across tile boundaries on the same baseline
    if gap <= 0.0:
        return True

    # Slightly wider inter-word gap for strictly horizontal micro-text rows
    if h_max <= 26.0 and gap <= 2.60 * h_min:
        if (
            cos_ang >= math.cos(math.radians(4.0))
            and (h_max / h_min) <= 1.40
            and perp_dist <= 0.30 * h_min
            and t_ov >= 0.58 * h_min
        ):
            return True

    return False


def _merge_tiled_collinear_quads(quads: List[np.ndarray]) -> Tuple[List[np.ndarray], int]:
    """Iteratively merge collinear and tile-overlap fragments along shared baselines."""
    if len(quads) <= 1:
        return list(quads), 0
    cur = [q.copy() for q in quads]
    merges = 0
    changed = True
    while changed and len(cur) > 1:
        changed = False
        n = len(cur)
        for i in range(n):
            for j in range(i + 1, n):
                if _can_merge_tiled_collinear(cur[i], cur[j]):
                    cur[i] = _merge_quad_pair(cur[i], cur[j])
                    cur.pop(j)
                    merges += 1
                    changed = True
                    break
            if changed:
                break
    return cur, merges


def _compute_tile_axis(length: int, max_tile: int, overlap_frac: float) -> Tuple[List[int], int]:
    """Partition a 1D axis into evenly spaced overlapping tiles of size <= max_tile."""
    if length <= max_tile:
        return [0], length
    ov = max(16, int(round(max_tile * overlap_frac)))
    n_tiles = max(2, int(math.ceil((length - ov) / float(max(1, max_tile - ov)))))
    eff_tile = min(
        max_tile,
        int(math.ceil(length / float(max(1.0, n_tiles - (n_tiles - 1) * overlap_frac)))),
    )
    step = float(length - eff_tile) / float(max(1, n_tiles - 1))
    starts = [int(round(i * step)) for i in range(n_tiles - 1)] + [length - eff_tile]
    return starts, eff_tile


def _region_coverage_frac(
    rx0: int,
    ry0: int,
    rx1: int,
    ry1: int,
    bboxes: List[List[int]],
) -> float:
    """Fast union coverage fraction of `bboxes` inside `[rx0, ry0, rx1, ry1]`."""
    rw = max(1, rx1 - rx0)
    rh = max(1, ry1 - ry0)
    if not bboxes:
        return 0.0
    grid = 64
    mask = np.zeros((grid, grid), dtype=np.uint8)
    for b in bboxes:
        bx0, by0, bw, bh = b[0], b[1], b[2], b[3]
        bx1, by1 = bx0 + bw, by0 + bh
        ix0 = max(rx0, bx0)
        iy0 = max(ry0, by0)
        ix1 = min(rx1, bx1)
        iy1 = min(ry1, by1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        gx0 = max(0, min(grid, int(math.floor((ix0 - rx0) * grid / float(rw)))))
        gy0 = max(0, min(grid, int(math.floor((iy0 - ry0) * grid / float(rh)))))
        gx1 = max(gx0 + 1, min(grid, int(math.ceil((ix1 - rx0) * grid / float(rw)))))
        gy1 = max(gy0 + 1, min(grid, int(math.ceil((iy1 - ry0) * grid / float(rh)))))
        mask[gy0:gy1, gx0:gx1] = 1
    return float(mask.mean())


def rescue_micro_text_tiled(
    ocr: RapidOCR,
    img_bgr: np.ndarray,
    existing_quads: List[np.ndarray],
    ui_bboxes: List[List[int]],
    scale: float = 2.0,
    max_tile_w: int = 1180,
    max_tile_h: int = 420,
    overlap_frac: float = 0.15,
    time_budget_sec: float = MICRO_TEXT_TIME_BUDGET_SEC,
    max_new: int = MICRO_TEXT_MAX_NEW_BOXES,
) -> List[np.ndarray]:
    """
    Multi-scale 2x tiled DBNet micro-text detection rescue for 6-14px tall ultra-wide
    lines missed by full-frame detection.

    Partitions the image into overlapping tiles, skips tiles heavily covered by
    already-filtered UI boxes, prioritizes non-UI / uncovered tiles first under a
    tight per-image time guard, runs 2x INTER_CUBIC upscaled DBNet, maps quads
    back by 1/scale, deduplicates against existing & UI boxes, and merges collinear
    / tile-spanning fragments.
    """
    H, W = img_bgr.shape[:2]
    if H < 16 or W < 16:
        return []

    eff_scale = max(1.25, float(scale))
    # Keep a single full-width tile if upscaled width fits inside DBNet max_side_len
    max_single_w = int(DET_MAX_SIDE_LEN / eff_scale)
    if W <= max_single_w:
        xs, tile_w = [0], W
    else:
        xs, tile_w = _compute_tile_axis(W, min(max_tile_w, max_single_w), overlap_frac)
    ys, tile_h = _compute_tile_axis(H, max_tile_h, overlap_frac)

    ex_bboxes = [quad_to_bbox(q, W, H) for q in existing_quads]
    ui_quads = [_bbox_to_quad(b) for b in ui_bboxes]

    tiles: List[Tuple[float, int, int, int, int]] = []
    for y0 in ys:
        y1 = min(H, y0 + tile_h)
        for x0 in xs:
            x1 = min(W, x0 + tile_w)
            ui_cov = _region_coverage_frac(x0, y0, x1, y1, ui_bboxes)
            if ui_cov >= 0.85:
                continue
            ex_cov = _region_coverage_frac(x0, y0, x1, y1, ex_bboxes)
            prio = ui_cov + 0.5 * ex_cov
            tiles.append((prio, x0, y0, x1, y1))

    if not tiles:
        return []
    tiles.sort(key=lambda t: (t[0], t[2], t[1]))

    t0 = time.perf_counter()
    raw_micro: List[np.ndarray] = []
    for ti, (_prio, x0, y0, x1, y1) in enumerate(tiles):
        if ti > 0 and (time.perf_counter() - t0) >= time_budget_sec:
            break
        tile_bgr = img_bgr[y0:y1, x0:x1]
        tw = x1 - x0
        th = y1 - y0
        up_w = max(16, int(round(tw * eff_scale)))
        up_h = max(16, int(round(th * eff_scale)))
        up_bgr = cv2.resize(tile_bgr, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        found_up = _run_det_pass(ocr, up_bgr, DET_THRESH_RESCUE, DET_BOX_THRESH_RESCUE)
        offset = np.array([float(x0), float(y0)], dtype=np.float32)
        for q_up in found_up:
            q_orig = (q_up / float(eff_scale)) + offset
            q_ord = order_quad_points(q_orig)
            if q_ord is None:
                continue
            _, _, qw, qh = quad_axes(q_ord)
            if min(qw, qh) < MICRO_TEXT_MIN_RAW_SIDE or (qw * qh) < MICRO_TEXT_MIN_RAW_AREA:
                continue
            if any(polygon_iou(q_ord, ex) >= 0.30 for ex in existing_quads):
                continue
            if any(
                polygon_iou(q_ord, uq) >= 0.30 or _quad_containment(q_ord, uq) >= 0.60
                for uq in ui_quads
            ):
                continue
            raw_micro.append(q_ord)

    if not raw_micro:
        return []

    deduped = _dedup_quads(raw_micro, iou_thr=0.55)
    merged, _ = _merge_tiled_collinear_quads(deduped)

    final_quads: List[np.ndarray] = []
    for q in merged:
        if any(polygon_iou(q, ex) >= 0.35 for ex in existing_quads):
            continue
        if any(
            polygon_iou(q, uq) >= 0.35 or _quad_containment(q, uq) >= 0.65
            for uq in ui_quads
        ):
            continue
        final_quads.append(q)

    if len(final_quads) > max_new:
        def _micro_prio(q: np.ndarray) -> Tuple[int, float]:
            _, _, qw, qh = quad_axes(q)
            return (1 if qw >= qh * 1.5 else 0, qw * qh)
        final_quads.sort(key=_micro_prio, reverse=True)
        final_quads = final_quads[:max_new]

    return final_quads


def _can_merge_collinear(q1: np.ndarray, q2: np.ndarray) -> bool:
    """
    Check whether two ordered quads are collinear fragments on the same baseline:
      - Handles overlapping splits (gap down to -0.65 * h_min when union expands span >= 1.12x)
      - Handles normal inline word gaps (up to 1.15 * h_min, <= 8 deg)
      - Handles wider same-baseline gaps across missed brackets/symbols (up to 2.20 * h_min
        when strictly collinear: <= 5 deg, height ratio <= 1.32, transverse overlap >= 0.62)
    """
    u1, v1, _w1, h1 = quad_axes(q1)
    u2, v2, _w2, h2 = quad_axes(q2)

    cos_ang = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    if cos_ang < math.cos(math.radians(8.0)):
        return False

    h_min = max(1.0, min(h1, h2))
    h_max = max(h1, h2)
    h_ratio = h_max / h_min
    if h_ratio > 1.38:
        return False

    # Shared local basis
    u = u1 + u2
    u /= max(float(np.linalg.norm(u)), 1e-6)
    v = np.array([-u[1], u[0]], dtype=np.float32)
    if float(np.dot(v, v1)) < 0:
        v = -v

    c1 = q1.mean(axis=0)
    c2 = q2.mean(axis=0)
    perp_dist = abs(float(np.dot(c2 - c1, v)))
    if perp_dist > 0.32 * h_min:
        return False

    t1 = q1 @ v
    t2 = q2 @ v
    t_ov = min(float(t1.max()), float(t2.max())) - max(float(t1.min()), float(t2.min()))
    if t_ov < 0.58 * h_min:
        return False

    s1 = q1 @ u
    s2 = q2 @ u
    s1_min, s1_max = float(s1.min()), float(s1.max())
    s2_min, s2_max = float(s2.min()), float(s2.max())
    if s1_min <= s2_min:
        gap = s2_min - s1_max
    else:
        gap = s1_min - s2_max

    # Overlapping collinear chunks (e.g. DBNet slicing a glyph across two boxes)
    if gap < 0.0:
        if gap < -0.65 * h_min:
            return False
        union_span = max(s1_max, s2_max) - min(s1_min, s2_min)
        max_span = max(1.0, s1_max - s1_min, s2_max - s2_min)
        if union_span < 1.12 * max_span:
            return False
        return True

    # Standard close gap
    if gap <= 1.15 * h_min:
        return True

    # Wider same-baseline gap (e.g. missed bracket/punctuation between words) -> stricter alignment
    if gap <= 2.20 * h_min:
        if (
            cos_ang >= math.cos(math.radians(5.0))
            and h_ratio <= 1.32
            and perp_dist <= 0.28 * h_min
            and t_ov >= 0.62 * h_min
        ):
            return True

    return False


def _merge_quad_pair(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Merge two collinear quads into a tight oriented 4-point quad covering both."""
    u1, v1, w1, _ = quad_axes(q1)
    u2, _, w2, _ = quad_axes(q2)
    # Weight orientation by longer fragment
    u = w1 * u1 + w2 * u2
    u /= max(float(np.linalg.norm(u)), 1e-6)
    v = np.array([-u[1], u[0]], dtype=np.float32)
    if float(np.dot(v, v1)) < 0:
        v = -v

    pts = np.vstack([q1, q2])
    s = pts @ u
    t = pts @ v
    s_min, s_max = float(s.min()), float(s.max())
    t_min, t_max = float(t.min()), float(t.max())

    tl = s_min * u + t_min * v
    tr = s_max * u + t_min * v
    br = s_max * u + t_max * v
    bl = s_min * u + t_max * v
    return np.array([tl, tr, br, bl], dtype=np.float32)


def merge_collinear_quads(quads: List[np.ndarray]) -> Tuple[List[np.ndarray], int]:
    """Iteratively merge closely aligned collinear fragments along the same baseline."""
    if len(quads) <= 1:
        return list(quads), 0

    cur = [q.copy() for q in quads]
    merges = 0
    changed = True
    while changed and len(cur) > 1:
        changed = False
        n = len(cur)
        for i in range(n):
            for j in range(i + 1, n):
                if _can_merge_collinear(cur[i], cur[j]):
                    merged = _merge_quad_pair(cur[i], cur[j])
                    cur[i] = merged
                    cur.pop(j)
                    merges += 1
                    changed = True
                    break
            if changed:
                break
    return cur, merges


# ----------------------------------------------------------------------------
# Stage 3: Conservative Normal-UI Text Filtering
# ----------------------------------------------------------------------------
def run_rapid_rec_batch(
    ocr: RapidOCR,
    crops_bgr: List[np.ndarray],
    *,
    ui_retry_max_aspect: float = 10.0,
) -> List[Tuple[str, float, bool]]:
    """
    Run PaddleOCR recognizer directly on rectified upright crops in batch.
    NOTE: We intentionally avoid running PaddleOCR's 180-deg `text_cls` on ultra-wide
    lines (w/h > 8) because `text_cls` squashes width to 192px and falsely flips wide
    horizontal Chinese/English text upside down! For short/normal crops with low upright
    score, we test an explicit 180-deg flip directly in `text_rec`.
    Returns list of (rec_text, rec_score, rec_from_rot180).
    """
    if not crops_bgr:
        return []

    rec_res, _ = ocr.text_rec(crops_bgr)
    out: List[Tuple[str, float, bool]] = []
    retry_indices: List[int] = []
    retry_crops: List[np.ndarray] = []

    for i, item in enumerate(rec_res or []):
        txt = str(item[0]) if item and len(item) >= 1 else ""
        sc = float(item[1]) if item and len(item) >= 2 and not math.isnan(float(item[1])) else 0.0
        out.append((txt, sc, False))
        h, w = crops_bgr[i].shape[:2]
        if sc < 0.72 and w / max(1.0, float(h)) <= ui_retry_max_aspect:
            retry_indices.append(i)
            retry_crops.append(cv2.rotate(crops_bgr[i], cv2.ROTATE_180))

    if retry_crops:
        rot_res, _ = ocr.text_rec(retry_crops)
        for idx, item in zip(retry_indices, rot_res or []):
            rtxt = str(item[0]) if item and len(item) >= 1 else ""
            rsc = float(item[1]) if item and len(item) >= 2 and not math.isnan(float(item[1])) else 0.0
            if rsc >= 0.85 and rsc > out[idx][1] + 0.15:
                out[idx] = (rtxt, rsc, True)

    return out


def is_cjk_ui_text(rec_text: str, rec_score: float) -> bool:
    """Rule A: Contains CJK characters with high rec confidence -> definitely normal UI."""
    cjk_hits = CJK_RE.findall(rec_text or "")
    if len(cjk_hits) >= 2 and rec_score >= UI_CJK_MIN_SCORE_MULTI:
        return True
    if len(cjk_hits) == 1:
        stripped = (rec_text or "").strip()
        if rec_score >= UI_CJK_MIN_SCORE_SINGLE:
            return True
        if len(stripped) >= 2 and rec_score >= UI_CJK_MIN_SCORE_MULTI:
            return True
    return False


def is_obvious_english_ui(rec_text: str, rec_score: float) -> bool:
    """
    Fast-path Rule B (0ms WuWa DP): None of the 7 WuWa fonts render lowercase English
    prose or standard HUD metadata; immediately drop when PaddleOCR is >= 0.90 confident.
    """
    if rec_score < 0.90:
        return False
    stripped = (rec_text or "").strip()
    if len(stripped) < 3 or CJK_RE.search(stripped):
        return False
    lower_cnt = sum(1 for ch in stripped if "a" <= ch <= "z")
    if lower_cnt >= 4:
        return True
    if lower_cnt >= 2 and len(stripped.split()) >= 2:
        return True
    if HUD_META_RE.search(stripped):
        return True
    return False


def is_high_conf_ascii_ui_candidate(rec_text: str, rec_score: float) -> bool:
    """Rule B trigger: high-confidence pure ASCII/Latin/digits/punctuation of len >= 3."""
    if rec_score < UI_LATIN_CHECK_SCORE:
        return False
    stripped = (rec_text or "").strip()
    if len(stripped) < UI_LATIN_MIN_LEN:
        return False
    if CJK_RE.search(stripped):
        return False
    alnum = sum(1 for ch in stripped if ch.isascii() and ch.isalnum())
    return alnum >= 2


def fast_coarse_wuwa_check(
    matcher: wf.Matcher,
    crop_pil: Image.Image,
    rec_text: str,
    rec_score: float,
    forced_font: Optional[str],
) -> Optional[str]:
    """
    Fast (~5-12ms) coarse-only cross-check for short/ALL-CAPS high-confidence ASCII UI
    candidates (e.g. 'WAVES', 'SETTINGS', '2026', '12345') without running full DP.
    Carefully defers fragmented/hollow glyphs (like segmented 7-segment digitaltube digits
    whose column runs outnumber characters) to Stage 4's DP matcher so real WuWa fonts
    are never falsely dropped.
    Returns UI filter reason string if clearly non-WuWa standard UI, else None.
    """
    import wuwa_font as wf

    stripped_ns = "".join((rec_text or "").split())
    ink, _ = wf.ink_mask_from_image(crop_pil, roi=None, prep="flat", thr_scale=1.0)
    ink = _clean_strip_border_artifacts(ink)
    raw_lines = wf.find_lines(ink > 0.30, min_h=6, min_ink=8)
    if not raw_lines:
        ink, _ = wf.ink_mask_from_image(crop_pil, roi=None, prep="adaptive", thr_scale=1.0)
        ink = _clean_strip_border_artifacts(ink)
        raw_lines = wf.find_lines(ink > 0.30, min_h=6, min_ink=8)
        if not raw_lines:
            return "standard_ui"

    ln = max(raw_lines, key=lambda x: x["y1"] - x["y0"])
    band = ink[ln["y0"]:ln["y1"] + 1, :]
    runs = wf._runs(band.max(axis=0) > 0.20)
    if not runs:
        return "standard_ui"

    # If a numeric/segmented string has many more column runs than characters (e.g.
    # 7-segment digitaltube digits whose disconnected strokes split into 2-3 runs per digit),
    # defer to Stage 4 DP rather than fast-rejecting!
    digit_frac = sum(1 for ch in stripped_ns if ch.isdigit()) / float(max(1, len(stripped_ns)))
    if len(stripped_ns) >= 3 and digit_frac >= 0.50 and len(runs) > len(stripped_ns) + 2:
        return None

    step = max(1, len(runs) // 12)
    scores = []
    wiki_hits = 0
    for a, b in runs[::step][:12]:
        c = wf._make_cell(band, a, b, ln["y0"])
        if c is None:
            continue
        sc, idx, _, _ = matcher.coarse_best(c.norm, c.aspect, font=forced_font)
        scores.append(sc)
        if matcher.entries[idx].get("in_wiki_table", True):
            wiki_hits += 1

    if not scores:
        return "standard_ui"
    mean_sc = float(np.mean(scores))
    if forced_font is None and wiki_hits == 0 and rec_score >= 0.85:
        return "standard_ui_digits"
    if mean_sc < 0.78:
        return "standard_ui"
    return None


# ----------------------------------------------------------------------------
# Stage 4: Multi-Prep Upstream Template Matching & Quality Filtering
# ----------------------------------------------------------------------------
def _segment_band_for_font(
    matcher: wf.Matcher,
    band: np.ndarray,
    y_off: int,
    forced_font: Optional[str],
) -> Tuple[List[wf.Cell], Optional[str], List[str]]:
    """
    Wrap upstream segmentation with forced_font DP support AND an O(|B|^2) complexity
    guard so dense dot-matrix / unmapped pseudo-script rows cannot explode runtime.
    """
    import wuwa_font as wf

    active = band.max(axis=0) > 0.20
    runs = wf._runs(active)
    if not runs:
        return [], None, []

    if len(runs) > DP_MAX_RUNS:
        cells = wf._segment_line_heuristic(matcher, band, y_off, merge_pass=False)
        return cells, forced_font, ["dp_guard_heuristic"]

    if forced_font is not None:
        ctx = wf._LineCtx(band, y_off)
        cells = None
        for min_seg, pen in ((0.82, 0.86), (0.74, 0.78), (0.66, 0.70)):
            cells = wf._dp_segment_line(matcher, ctx, font=forced_font, min_seg=min_seg, pen=pen)
            if cells is not None:
                break
        if cells is not None:
            cells, mnotes = wf._post_merge_cells(matcher, cells, band, y_off, forced_font)
            cells, lnotes = wf._apply_ligature_rules(matcher, cells, band, y_off, forced_font)
            cleaned = [
                c for c in cells
                if float(c.mask.sum()) >= 2.5 and not (c.mask.shape[0] <= 1 and c.mask.shape[1] <= 1)
            ]
            for i, c in enumerate(cleaned):
                c.index = i
            if cleaned:
                return cleaned, forced_font, mnotes + lnotes
    return wf.segment_line_into_cells(matcher, band, y_off, merge_pass=True)


def _clean_strip_border_artifacts(ink: np.ndarray) -> np.ndarray:
    """
    Remove foreign background slabs / metallic edge highlights touching the outer
    frame of a rectified text strip so they cannot bridge glyphs horizontally or
    fuse into edge letters:
      1) Strip solid full-height columns (>=90% ink) inward from left/right edges
         (e.g. bright webpage / HUD panel outside a dark text card) WITHOUT deleting
         adjacent edge glyphs that happen to touch the card border.
      2) Remove wide horizontal border bars/bevels touching y=0 or y=H-1 whose
         width >= 2.0 * strip_height and staying near the top/bottom edge.
    """
    H, W = ink.shape
    if H < 12 or W < 16:
        return ink

    cleaned = ink.copy()
    mask_u8 = (cleaned > 0.25).astype(np.uint8)

    # Rule 1: Trim solid full-height foreign slabs from extreme left/right borders only
    col_fill = mask_u8.mean(axis=0)
    left_trim = 0
    while left_trim < W // 3 and col_fill[left_trim] >= 0.90:
        left_trim += 1
    right_trim = 0
    while right_trim < W // 3 and col_fill[W - 1 - right_trim] >= 0.90:
        right_trim += 1
    if left_trim > 0:
        cleaned[:, :left_trim] = 0.0
    if right_trim > 0:
        cleaned[:, W - right_trim:] = 0.0

    # Rule 2: Remove wide horizontal border smear / bevel / underline touching top or bottom
    mask_u8 = (cleaned > 0.25).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return cleaned

    for cid in range(1, num_labels):
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cy = float(centroids[cid][1])

        touches_y_edge = (y == 0) or (y + h >= H)
        if touches_y_edge and w >= 2.0 * H and (h <= 0.45 * H or cy <= 0.22 * H or cy >= 0.78 * H):
            cleaned[labels == cid] = 0.0

    return cleaned


def _decode_mask_lines(
    matcher: wf.Matcher,
    ink: np.ndarray,
    info: Dict[str, Any],
    forced_font: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], np.ndarray]:
    """Run border cleanup + find_lines + segment + evaluate_line on an ink mask."""
    import wuwa_font as wf

    ink = _clean_strip_border_artifacts(ink)
    mask_bool = ink > 0.30
    raw_lines = wf.find_lines(mask_bool, min_h=6, min_ink=8)
    H, W = ink.shape
    if not raw_lines:
        return [], info, ink

    decoded: List[Dict[str, Any]] = []
    max_h = max(ln["y1"] - ln["y0"] + 1 for ln in raw_lines)

    for ln in raw_lines:
        lh = ln["y1"] - ln["y0"] + 1
        touches_border = (ln["y0"] <= 2) or (ln["y1"] >= H - 3)
        band = ink[ln["y0"]:ln["y1"] + 1, :]
        cells, fhint, lnotes = _segment_band_for_font(matcher, band, ln["y0"], forced_font)
        if not cells:
            continue
        ev = wf.evaluate_line(matcher, cells, lh, forced_font=forced_font, font_hint=fhint)
        if not ev:
            continue
        if lnotes:
            merged_n = sum(1 for n in lnotes if n == "solaris_dot_merged")
            if merged_n:
                ev["notes"].append(
                    "已按索拉里斯通用体规则把 %d 对紧邻小点（各像逗号）合并为句点 '.'（同形歧义，见 report.json）"
                    % merged_n
                )
            pm = [n for n in lnotes if n.startswith("post_merged:")]
            if pm:
                ev["notes"].append(
                    "分割后合并校验合并了 %d 处相邻小块：%s" % (len(pm), "; ".join(pm[:6]))
                )

        mean_sc = float(np.mean([c["top"]["score"] if c["top"] else 0.0 for c in ev["cells"]]))
        if len(raw_lines) > 1 and touches_border and lh < 0.42 * max_h and mean_sc < wf.OK_SCORE:
            continue

        x0 = min(c.x0 for c in cells)
        x1 = max(c.x1 for c in cells)
        y0 = min(c.y0 for c in cells)
        y1 = max(c.y1 for c in cells)
        decoded.append({
            "cells": cells,
            "eval": ev,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "strip_w": W,
            "strip_h": H,
        })

    return decoded, info, ink


def _decode_strip_single_prep(
    matcher: wf.Matcher,
    crop_pil: Image.Image,
    prep: str,
    invert: Optional[bool],
    forced_font: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], np.ndarray]:
    """Run upstream ink_mask + border cleanup + find_lines + segment + evaluate_line on one strip."""
    import wuwa_font as wf

    ink, info = wf.ink_mask_from_image(crop_pil, roi=None, prep=prep, thr_scale=1.0, invert=invert)
    return _decode_mask_lines(matcher, ink, info, forced_font)


def _ink_mask_white_core(crop_pil: Image.Image) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Rescue preprocessor 1: Achromatic white-core extraction for bright white-core text
    surrounded by saturated neon/glow halos (e.g., magenta/pink/cyan domain banners).
    Returns (ink_float, info) or None if the strip has negligible color saturation.
    """
    import wuwa_font as wf

    arr = np.asarray(crop_pil, dtype=np.float32)
    H, W = arr.shape[:2]
    if H < 8 or W < 8:
        return None
    core = np.min(arr, axis=2)
    sat = np.max(arr, axis=2) - core
    if float(np.percentile(sat, 90)) < 55.0 and float(sat.mean()) < 22.0:
        return None

    if wf.ndi is not None:
        sigma = max(6.0, min(H, W) / 10.0)
        local = wf.ndi.gaussian_filter(core, sigma=sigma)
    else:
        local = np.full_like(core, float(np.median(core)))
    diff = np.clip(core - local, 0.0, None)
    scale = float(np.percentile(diff, 99.7)) or 1.0
    d8 = np.clip(diff / scale * 255.0, 0, 255).astype(np.uint8)
    thr = max(48, wf._otsu(d8))
    soft = np.clip((diff / scale * 255.0 - thr * 0.48) / max(1.0, 255.0 - thr * 0.48), 0.0, 1.0).astype(np.float32)
    info = {"prep": "white_core", "width": W, "height": H, "thr": int(thr), "complex_bg": False}
    return soft, info


def _apply_morph_close_mask(ink: np.ndarray) -> Optional[np.ndarray]:
    """
    Rescue preprocessor 2: Gentle morphological closing to fuse LED dot-matrix squares
    into continuous strokes when a mask is heavily micro-fragmented.
    """
    H, W = ink.shape
    if H < 12 or W < 16:
        return None
    mask_u8 = (ink > 0.30).astype(np.uint8)
    num_cc, _, _, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    expected_chars = max(3.0, float(W) / max(1.0, float(H)))
    if (num_cc - 1) < 2.2 * expected_chars:
        return None

    k = int(round(H * 0.06))
    k = max(3, min(25, k | 1))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx((ink * 255.0).clip(0, 255).astype(np.uint8), cv2.MORPH_CLOSE, ker)
    return closed.astype(np.float32) / 255.0


def _line_stats(matcher: wf.Matcher, item: Dict[str, Any]) -> Dict[str, Any]:
    ev = item["eval"]
    cells = ev["cells"]
    n = len(cells)
    scores = [c["top"]["score"] if c["top"] else 0.0 for c in cells]
    ok_cnt = sum(1 for c in cells if c["status"] == "OK")
    fail_cnt = sum(1 for c in cells if c["status"] == "FAIL")
    non_fail_cnt = n - fail_cnt
    split_cnt = sum(1 for c in cells if bool(c["cell"].split))
    alnum_cnt = sum(
        1 for c in cells
        if c["top"] and bool(ALNUM_OR_GREEK_RE.search(c["top"]["ch"]))
    )
    wiki_flags = [
        bool(matcher.entries[c["top"]["idx"]].get("in_wiki_table", True))
        if c["top"] else False
        for c in cells
    ]
    wiki_scores = [sc for sc, wk in zip(scores, wiki_flags) if wk]
    x_span = float(item["x1"] - item["x0"] + 1) / float(max(1, item["strip_w"]))
    return {
        "n": n,
        "ok_cnt": ok_cnt,
        "fail_cnt": fail_cnt,
        "mean_score": float(np.mean(scores)) if scores else 0.0,
        "max_score": float(np.max(scores)) if scores else 0.0,
        "ok_ratio": ok_cnt / float(max(1, n)),
        "fail_ratio": fail_cnt / float(max(1, n)),
        "non_fail_ratio": non_fail_cnt / float(max(1, n)),
        "split_ratio": split_cnt / float(max(1, n)),
        "alnum_cnt": alnum_cnt,
        "wiki_cnt": sum(wiki_flags),
        "wiki_mean": float(np.mean(wiki_scores)) if wiki_scores else 0.0,
        "x_span": x_span,
        "valid_margin": 1 if (ev["font_margin"] is None or ev["font_margin"] >= 0.025) else 0,
    }


def _prep_rank_key(matcher: wf.Matcher, lines: List[Dict[str, Any]]) -> Tuple:
    """Rank competing preprocessing outputs without rewarding punctuation or low-score hallucinations."""
    if not lines:
        return (-1, 0.0, 0, 0.0, 0)
    stats = [_line_stats(matcher, ln) for ln in lines]
    total_n = sum(s["n"] for s in stats)
    total_alnum = sum(s["alnum_cnt"] for s in stats)
    alnum_ratio = total_alnum / float(max(1, total_n))
    weighted_mean = sum(s["mean_score"] * s["n"] for s in stats) / float(max(1, total_n))
    weighted_ok = sum(s["ok_ratio"] * s["n"] for s in stats) / float(max(1, total_n))
    weighted_nf = sum(s["non_fail_ratio"] * s["n"] for s in stats) / float(max(1, total_n))
    max_span = max(s["x_span"] for s in stats)
    # Only credit font_margin when text quality is at least borderline plausible (>=0.65)
    # and not punctuation-dominated (prevents 0.41 punctuation garbage beating 0.52 real glyphs!)
    valid_m = min(s["valid_margin"] for s in stats) if (weighted_mean >= 0.65 and alnum_ratio >= 0.50) else 0

    substantial = 1 if (weighted_nf >= 0.45 and total_alnum >= 2 and alnum_ratio >= 0.50 and max_span >= 0.28) else 0
    punct_pen = 0.0 if alnum_ratio >= 0.50 else -0.15
    composite = weighted_mean + punct_pen + 0.02 * min(total_alnum, 8) / 8.0 + 0.03 * min(max_span, 0.85)
    return (
        substantial,
        round(weighted_ok, 3),
        valid_m,
        round(composite, 4),
        min(total_n, 40),
    )


def _wrap_cand(
    matcher: wf.Matcher,
    lines: List[Dict[str, Any]],
    info: Dict[str, Any],
    ink: np.ndarray,
    prep_used: str,
) -> Dict[str, Any]:
    return {
        "lines": lines,
        "info": info,
        "ink": ink,
        "prep_used": prep_used,
        "rank": _prep_rank_key(matcher, lines),
        "mean_score": float(np.mean([_line_stats(matcher, ln)["mean_score"] for ln in lines])),
        "all_ok": all(ln["eval"]["status"] == "OK" for ln in lines),
    }


def _decode_strip_multi_prep_one_orient(
    matcher: wf.Matcher,
    crop_pil: Image.Image,
    forced_font: Optional[str],
    quick_only: bool = False,
    cluttered_scene: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Try flat -> adaptive(auto) -> adaptive(opposite) and return best verified candidate.
    """
    import wuwa_font as wf

    candidates: List[Dict[str, Any]] = []

    # 1) flat
    lines_f, info_f, ink_f = _decode_strip_single_prep(matcher, crop_pil, "flat", None, forced_font)
    if lines_f:
        cand_f = _wrap_cand(matcher, lines_f, info_f, ink_f, "flat")
        candidates.append(cand_f)
        min_fm = min(
            (ln["eval"]["font_margin"] if ln["eval"]["font_margin"] is not None else 1.0)
            for ln in lines_f
        )
        if (
            cand_f["all_ok"]
            and cand_f["mean_score"] >= 0.88
            and min_fm >= 0.03
            and not info_f.get("complex_bg", False)
        ):
            return cand_f

    # 2) adaptive (auto invert)
    lines_a, info_a, ink_a = _decode_strip_single_prep(matcher, crop_pil, "adaptive", None, forced_font)
    auto_inv = bool(info_a.get("invert", True))
    if lines_a:
        tag_a = "adaptive_inv" if auto_inv else "adaptive_noinv"
        candidates.append(_wrap_cand(matcher, lines_a, info_a, ink_a, tag_a))

    # 3) adaptive (opposite invert) if best so far isn't all OK >= 0.84
    best_so_far = max(candidates, key=lambda c: c["rank"]) if candidates else None
    skip_opp_clutter = (
        cluttered_scene
        and best_so_far is not None
        and best_so_far["mean_score"] < 0.56
        and not info_f.get("complex_bg", True)
        and info_f.get("border_uniformity", 0.0) >= 0.72
    )
    need_opp = (not quick_only) and (not skip_opp_clutter) and (
        best_so_far is None
        or (not best_so_far["all_ok"])
        or best_so_far["mean_score"] < wf.OK_SCORE
    )
    if need_opp:
        opp_inv = not auto_inv
        lines_o, info_o, ink_o = _decode_strip_single_prep(matcher, crop_pil, "adaptive", opp_inv, forced_font)
        if lines_o:
            tag_o = "adaptive_inv" if opp_inv else "adaptive_noinv"
            candidates.append(_wrap_cand(matcher, lines_o, info_o, ink_o, tag_o))

    if not candidates:
        return None
    return max(candidates, key=lambda c: c["rank"])


def _apply_horizontal_shear(crop_pil: Image.Image, angle_deg: float) -> Image.Image:
    """Apply horizontal deskew shear around strip vertical center using BORDER_REPLICATE."""
    arr = np.asarray(crop_pil, dtype=np.uint8)
    H, W = arr.shape[:2]
    sh = math.tan(math.radians(angle_deg))
    pad = int(math.ceil(abs(sh) * H * 0.6))
    out_w = W + 2 * pad
    # Shift x by +pad and shear around y = H/2
    M = np.array([[1.0, sh, pad - sh * (H * 0.5)], [0.0, 1.0, 0.0]], dtype=np.float32)
    warped = cv2.warpAffine(
        arr,
        M,
        (out_w, H),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(warped)


def _prep_spec_from_tag(tag: str) -> Tuple[str, Optional[bool]]:
    if tag.startswith("flat"):
        return "flat", None
    if tag.startswith("adaptive"):
        return "adaptive", ("_inv" in tag and "_noinv" not in tag)
    return "flat", None


def decode_strip_multi_prep(
    matcher: wf.Matcher,
    crop_pil: Image.Image,
    forced_font: Optional[str],
    allow_rot180: bool = True,
    total_candidates: int = 1,
) -> Optional[Dict[str, Any]]:
    """
    Multi-prep decoding + rescue preprocessors (white_core, morph_close) +
    lean 180-deg flip + perspective aspect-stretch + mild horizontal deskew.
    """
    cluttered_scene = total_candidates > 10
    best = _decode_strip_multi_prep_one_orient(
        matcher, crop_pil, forced_font, quick_only=False, cluttered_scene=cluttered_scene
    )
    upright_mean = best["mean_score"] if best else 0.0
    upright_fail = (best is None) or any(ln["eval"]["status"] == "FAIL" for ln in best["lines"])

    if best is not None:
        best["rotated_180"] = False
        best["crop_pil"] = crop_pil

    # Early-reject hopeless strips in cluttered multi-box scenes (prevents 60s timeouts on pseudo-scripts)
    if cluttered_scene and upright_mean < 0.58:
        return best

    # 1) Rescue Preprocessor A: morph_close (for LED dot-matrix banners when standard preps fail < 0.78)
    if (best is None or upright_mean < 0.78) and best is not None:
        mc_ink = _apply_morph_close_mask(best["ink"])
        if mc_ink is not None:
            mc_lines, mc_info, mc_ink_cl = _decode_mask_lines(
                matcher, mc_ink, dict(best["info"], prep="morph_close"), forced_font
            )
            if mc_lines:
                cand_mc = _wrap_cand(matcher, mc_lines, mc_info, mc_ink_cl, best["prep_used"] + "+morph_close")
                if cand_mc["mean_score"] >= max(0.66, upright_mean + 0.02) and cand_mc["rank"] > best["rank"]:
                    cand_mc["rotated_180"] = False
                    cand_mc["crop_pil"] = crop_pil
                    best = cand_mc
                    upright_mean = best["mean_score"]
                    upright_fail = any(ln["eval"]["status"] == "FAIL" for ln in best["lines"])

    # 2) Rescue Preprocessor B: white_core (for white-core text on saturated neon glow)
    if best is None or upright_mean < 0.78:
        wc = _ink_mask_white_core(crop_pil)
        if wc is not None:
            wc_ink, wc_info = wc
            wc_lines, wc_info, wc_ink_cl = _decode_mask_lines(matcher, wc_ink, wc_info, forced_font)
            if wc_lines:
                cand_wc = _wrap_cand(matcher, wc_lines, wc_info, wc_ink_cl, "white_core")
                if cand_wc["mean_score"] >= max(0.66, upright_mean + 0.02) and (best is None or cand_wc["rank"] > best["rank"]):
                    cand_wc["rotated_180"] = False
                    cand_wc["crop_pil"] = crop_pil
                    best = cand_wc
                    upright_mean = best["mean_score"]
                    upright_fail = any(ln["eval"]["status"] == "FAIL" for ln in best["lines"])

    # 3) Lean 180-deg orientation rescue (run ONLY the single winning upright prep — 3x faster!)
    if allow_rot180 and (upright_mean < 0.78 or upright_fail):
        rot_pil = crop_pil.transpose(Image.ROTATE_180)
        r_prep, r_inv = _prep_spec_from_tag(best["prep_used"]) if best is not None else ("flat", None)
        r_lines, r_info, r_ink = _decode_strip_single_prep(matcher, rot_pil, r_prep, r_inv, forced_font)
        if r_lines:
            cand_rot = _wrap_cand(matcher, r_lines, r_info, r_ink, (best["prep_used"] if best else r_prep) + "_rot180")
            if cand_rot["mean_score"] >= upright_mean + 0.06 and cand_rot["mean_score"] >= 0.76 and cand_rot["rank"] > (best["rank"] if best else (-2,)):
                cand_rot["rotated_180"] = True
                cand_rot["crop_pil"] = rot_pil
                best = cand_rot
                upright_mean = best["mean_score"]
                upright_fail = any(ln["eval"]["status"] == "FAIL" for ln in best["lines"])

    # 4) General perspective aspect-ratio foreshortening rescue (handles oblique 3D wall signs
    #    where DBNet's minAreaRect removes rotation but leaves horizontal/vertical foreshortening)
    if best is not None and (upright_fail or upright_mean < 0.78) and not cluttered_scene:
        base_pil = best["crop_pil"]
        base_rot = bool(best.get("rotated_180", False))
        base_rank = best["rank"]
        base_tag = best["prep_used"]
        bw, bh = base_pil.size
        s_prep, s_inv = _prep_spec_from_tag(base_tag)
        # If flat wasn't the winning prep but strip has clean uniform background, also try flat
        preps_to_scale: List[Tuple[str, Optional[bool], str]] = [(s_prep, s_inv, base_tag)]
        if s_prep != "flat":
            preps_to_scale.append(("flat", None, "flat"))
        best_aspect = None
        for sx in (1.40, 0.72):
            nw = max(12, int(round(bw * sx)))
            if nw > 3200:
                continue
            rs_pil = base_pil.resize((nw, bh), Image.BICUBIC)
            for p_name, p_inv, p_tag in preps_to_scale:
                if p_tag.startswith("white_core"):
                    wc_s = _ink_mask_white_core(rs_pil)
                    if wc_s is None:
                        continue
                    s_lines, s_info, s_ink = _decode_mask_lines(matcher, wc_s[0], wc_s[1], forced_font)
                else:
                    s_lines, s_info, s_ink = _decode_strip_single_prep(matcher, rs_pil, p_name, p_inv, forced_font)
                if not s_lines:
                    continue
                cand_s = _wrap_cand(matcher, s_lines, s_info, s_ink, "%s_sx%.2f" % (p_tag, sx))
                if cand_s["mean_score"] >= upright_mean + 0.06 and cand_s["mean_score"] >= 0.70 and cand_s["rank"] > base_rank:
                    if best_aspect is None or cand_s["rank"] > best_aspect["rank"]:
                        cand_s["rotated_180"] = base_rot
                        cand_s["crop_pil"] = rs_pil
                        best_aspect = cand_s
        if best_aspect is not None:
            best = best_aspect
            upright_mean = best["mean_score"]
            upright_fail = any(ln["eval"]["status"] == "FAIL" for ln in best["lines"])

    # 5) Mild perspective shear-deskew rescue (only when borderline 0.66..0.82)
    if best is not None and (upright_fail or upright_mean < 0.80) and 0.66 <= upright_mean < 0.82:
        base_pil = best["crop_pil"]
        base_rot = bool(best.get("rotated_180", False))
        base_rank = best["rank"]
        base_prep_tag = best["prep_used"]
        sh_prep, sh_inv = _prep_spec_from_tag(base_prep_tag)
        best_shear = None
        for ang in (-10.0, 10.0):
            sh_pil = _apply_horizontal_shear(base_pil, ang)
            sh_lines, sh_info, sh_ink = _decode_strip_single_prep(
                matcher, sh_pil, sh_prep, sh_inv, forced_font
            )
            if not sh_lines:
                continue
            cand_sh = _wrap_cand(matcher, sh_lines, sh_info, sh_ink, base_prep_tag + ("_deskew%+d" % int(ang)))
            if cand_sh["mean_score"] >= upright_mean + 0.04 and cand_sh["mean_score"] >= 0.78 and cand_sh["rank"] > base_rank:
                if best_shear is None or cand_sh["rank"] > best_shear["rank"]:
                    cand_sh["rotated_180"] = base_rot
                    cand_sh["crop_pil"] = sh_pil
                    best_shear = cand_sh
        if best_shear is not None:
            return best_shear

    return best


def should_filter_as_standard_ui(
    matcher: wf.Matcher,
    rec_text: str,
    rec_score: float,
    wuwa_cand: Optional[Dict[str, Any]],
    forced_font: Optional[str],
) -> Optional[str]:
    """
    Rule B cross-check: Decide whether a high-confidence ASCII/Latin/digit box
    is normal game UI text rather than real WuWa font.
    Returns reason string if it should be filtered, else None.
    """
    if wuwa_cand is None or not wuwa_cand["lines"]:
        return "standard_ui"

    stats_list = [_line_stats(matcher, ln) for ln in wuwa_cand["lines"]]
    total_n = sum(s["n"] for s in stats_list)
    mean_sc = sum(s["mean_score"] * s["n"] for s in stats_list) / float(max(1, total_n))
    total_wiki = sum(s["wiki_cnt"] for s in stats_list)
    wiki_mean = (
        sum(s["wiki_mean"] * s["wiki_cnt"] for s in stats_list) / float(total_wiki)
        if total_wiki > 0 else 0.0
    )
    all_ok = all(ln["eval"]["status"] == "OK" for ln in wuwa_cand["lines"])

    # Guard for ordinary sans-serif digits (0-9) matching solaris/federation fallback glyphs
    if forced_font is None and total_n > 0:
        if total_wiki == 0 and rec_score >= 0.85:
            return "standard_ui_digits"
        if total_wiki < total_n * 0.5 and wiki_mean < UI_WUWA_GUARD_MEAN and rec_score >= 0.88:
            return "standard_ui_mixed_digits"

    # Clearly below WuWa template threshold -> standard UI
    if mean_sc < UI_WUWA_GUARD_MEAN:
        return "standard_ui"

    # Borderline WuWa (not OK) while PaddleOCR is overwhelmingly confident -> standard UI
    if (not all_ok) and mean_sc < (rec_score - 0.08):
        return "standard_ui"

    return None


def filter_decoded_line_noise(
    matcher: wf.Matcher,
    ln_item: Dict[str, Any],
    ui_rec_text: str,
    ui_rec_score: float,
    filter_ui_mode: str,
    forced_font: Optional[str],
) -> Tuple[bool, Optional[str]]:
    """
    Decide whether a decoded line is genuine text to keep, or background noise /
    ordinary non-wiki UI digits to drop.
    Returns (keep_bool, drop_or_ui_reason).
    Also applies conservative single-glyph / tiny-margin status guards (never loosens thresholds!).
    """
    import wuwa_font as wf

    ev = ln_item["eval"]
    st = _line_stats(matcher, ln_item)
    n = st["n"]

    if n == 0:
        return False, "empty_cells"

    # Drop pure punctuation / blurry dot-lines (UI bullets, dashes, sub-caption dots)
    if forced_font is None:
        if st["alnum_cnt"] == 0:
            return False, "punctuation_noise"
        if n >= 3 and (st["alnum_cnt"] / float(n)) <= 0.35 and ev["status"] != "OK":
            return False, "punctuation_dominated_noise"

    # Drop isolated single non-matching blob
    if n == 1 and st["mean_score"] < 0.80:
        return False, "single_low_score_blob"

    # Drop lines consisting 100% of non-wiki fallback digits (e.g. ordinary HUD numbers '1', '2',
    # '90', '2026' matching solaris/federation's sans-serif fallback digits, NOT WuWa cipher!)
    # Note: digitaltube and lahai-roi digits ALL have in_wiki_table=True and are never affected.
    if filter_ui_mode == "auto" and forced_font is None and st["wiki_cnt"] == 0:
        return False, "standard_ui_digits"

    # Drop pure background texture / low-evidence junk FAIL boxes
    if st["max_score"] < wf.MIN_SCORE:
        return False, "all_fail_noise"

    fm = ev.get("font_margin")
    if ev["status"] == "FAIL":
        if st["mean_score"] < 0.66:
            return False, "low_mean_fail_noise"
        if st["ok_cnt"] == 0 and st["fail_ratio"] >= 0.70 and (fm is not None and fm < 0.025):
            return False, "weak_margin_fail_noise"
        if st["ok_cnt"] == 0 and st["fail_ratio"] >= 0.50 and (fm is not None and fm < 0.015):
            return False, "tiny_margin_fail_noise"
        if n <= 3 and st["mean_score"] < 0.74:
            return False, "short_fail_noise"
        if st["ok_cnt"] == 0 and st["split_ratio"] >= 0.70:
            return False, "split_bar_fail_noise"

    if st["non_fail_ratio"] < 0.30 and st["mean_score"] < 0.66:
        return False, "mostly_fail_noise"

    # Safety guards: NEVER let an isolated 1-char blob or near-zero cross-font margin claim OK
    if n == 1 and ev["status"] == "OK":
        if st["mean_score"] < 0.90 or (fm is not None and fm < 0.04):
            ev["status"] = "CHECK"
            ev["notes"].append("孤立单字形上下文不足，降级为 CHECK 需复核")
    elif n >= 2 and ev["status"] == "OK" and fm is not None and fm < 0.015:
        ev["status"] = "CHECK"
        ev["notes"].append("字体判定差距极小（%.3f），降级为 CHECK 需复核" % fm)

    return True, None


def filter_clutter_against_dominant_ok(
    matcher: wf.Matcher,
    kept_lines: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Stage 4b: When an image already contains >= 1 high-confidence OK WuWa line
    (font_margin >= 0.05), drop extra low-evidence FAIL clutter lines (especially
    foreign-font background garbage) into dropped_boxes so they don't spike CER
    or downgrade a clean OK result to FAIL.
    """
    if len(kept_lines) <= 1:
        return kept_lines, []

    ok_lines = [
        ln for ln in kept_lines
        if ln["eval"]["status"] == "OK"
        and (ln["eval"]["font_margin"] is None or ln["eval"]["font_margin"] >= 0.05)
    ]
    if not ok_lines:
        return kept_lines, []

    font_weights: Dict[str, int] = {}
    for ln in ok_lines:
        fid = ln["eval"]["font"]
        font_weights[fid] = font_weights.get(fid, 0) + len(ln["eval"]["cells"])
    dominant_font = max(font_weights.items(), key=lambda kv: kv[1])[0]

    kept_out: List[Dict[str, Any]] = []
    dropped_out: List[Dict[str, Any]] = []
    for ln in kept_lines:
        ev = ln["eval"]
        if ev["status"] == "FAIL":
            st = _line_stats(matcher, ln)
            ms = st["mean_score"]
            if ms < 0.73 or (ev["font"] != dominant_font and ms < 0.78):
                dropped_out.append({
                    "bbox": ln["orig_bbox"],
                    "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in np.asarray(ln["orig_quad"], dtype=np.float32)],
                    "font": ev["font"],
                    "text": ev["text"],
                    "mean_score": round(ms, 4),
                    "status": ev["status"],
                    "reason": "clutter_fail_vs_dominant_ok",
                })
                continue
        kept_out.append(ln)
    return kept_out, dropped_out


# ----------------------------------------------------------------------------
# Stage 5: Graceful Fallback to Whole-Image Upstream Decode
# ----------------------------------------------------------------------------
def run_whole_image_upstream(
    pil: Image.Image,
    matcher: wf.Matcher,
    forced_font: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run upstream's whole-image ink_mask -> find_lines -> segment -> evaluate_line."""
    import wuwa_font as wf

    W, H = pil.size
    ink_f, info_f = wf.ink_mask_from_image(pil, roi=None, prep="flat", thr_scale=1.0)
    preps_to_try: List[Tuple[str, Optional[bool], Optional[np.ndarray], Optional[Dict[str, Any]]]] = [
        ("flat", None, ink_f, info_f),
    ]
    if info_f.get("complex_bg", False):
        preps_to_try.append(("adaptive", None, None, None))

    best_bundle = None
    best_rank = (-1, 0.0, 0, 0.0, 0)

    for prep_name, inv, cached_ink, cached_info in preps_to_try:
        if cached_ink is not None and cached_info is not None:
            ink, info = cached_ink, cached_info
        else:
            ink, info = wf.ink_mask_from_image(pil, roi=None, prep=prep_name, thr_scale=1.0, invert=inv)
        raw_lines = wf.find_lines(ink > 0.30)
        bundle = []
        for ln in raw_lines:
            band = ink[ln["y0"]:ln["y1"] + 1, :]
            cells, fhint, lnotes = _segment_band_for_font(matcher, band, ln["y0"], forced_font)
            if not cells:
                continue
            ev = wf.evaluate_line(matcher, cells, ln["y1"] - ln["y0"] + 1, forced_font=forced_font, font_hint=fhint)
            if not ev:
                continue
            if lnotes:
                merged_n = sum(1 for n in lnotes if n == "solaris_dot_merged")
                if merged_n:
                    ev["notes"].append(
                        "已按索拉里斯通用体规则把 %d 对紧邻小点（各像逗号）合并为句点 '.'（同形歧义，见 report.json）"
                        % merged_n
                    )
                pm = [n for n in lnotes if n.startswith("post_merged:")]
                if pm:
                    ev["notes"].append(
                        "分割后合并校验合并了 %d 处相邻小块：%s" % (len(pm), "; ".join(pm[:6]))
                    )
            x0 = min(c.x0 for c in cells)
            x1 = max(c.x1 for c in cells)
            y0 = min(c.y0 for c in cells)
            y1 = max(c.y1 for c in cells)
            # Crop rectified-equivalent strip for unified line artifact rendering
            pad = 10
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(W - 1, x1 + pad), min(H - 1, y1 + pad)
            strip_pil = pil.crop((cx0, cy0, cx1 + 1, cy1 + 1))
            # Re-base cell coordinates relative to strip_pil for line montage consistency
            strip_cells = []
            for c in cells:
                sc = wf.Cell(c.x0 - cx0, c.x1 - cx0, c.y0 - cy0, c.y1 - cy0, c.mask, c.norm, c.aspect)
                sc.index = c.index
                sc.split = c.split
                sc.score = c.score
                sc.best_idx = c.best_idx
                strip_cells.append(sc)
            for evc, sc in zip(ev["cells"], strip_cells):
                evc["cell"] = sc

            tag = prep_name if prep_name == "flat" else ("adaptive_inv" if info.get("invert") else "adaptive_noinv")
            quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
            bundle.append({
                "cells": strip_cells,
                "eval": ev,
                "x0": 0,
                "y0": 0,
                "x1": strip_pil.width - 1,
                "y1": strip_pil.height - 1,
                "strip_w": strip_pil.width,
                "strip_h": strip_pil.height,
                "orig_quad": quad,
                "orig_bbox": [int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)],
                "crop_pil": strip_pil,
                "prep_used": tag,
                "ui_rec_raw": None,
                "ink": ink[cy0:cy1 + 1, cx0:cx1 + 1],
            })
        rk = _prep_rank_key(matcher, bundle)
        if bundle and rk > best_rank:
            best_rank = rk
            best_bundle = bundle

    return (best_bundle or []), info_f


# ----------------------------------------------------------------------------
# Visual Artifacts: Overlay, Rectified Line Montage, Review Sheet
# ----------------------------------------------------------------------------
def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    fill: Tuple[int, int, int],
    width: int = 2,
    dash_len: float = 8.0,
    gap_len: float = 5.0,
):
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-3:
        return
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        seg_end = min(dist, pos + dash_len)
        draw.line(
            [(x0 + dx * pos, y0 + dy * pos), (x0 + dx * seg_end, y0 + dy * seg_end)],
            fill=fill,
            width=width,
        )
        pos += dash_len + gap_len


def _draw_quad_outline(
    draw: ImageDraw.ImageDraw,
    quad: np.ndarray,
    color: Tuple[int, int, int],
    width: int = 2,
    dashed: bool = False,
):
    pts = [(float(p[0]), float(p[1])) for p in quad]
    for i in range(4):
        p0, p1 = pts[i], pts[(i + 1) % 4]
        if dashed:
            _draw_dashed_line(draw, p0, p1, fill=color, width=width)
        else:
            draw.line([p0, p1], fill=color, width=width)


@lru_cache(maxsize=16)
def pil_label_font(size: int = 16):
    """Keep overlay rendering independent of the template matcher and SciPy."""
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_label(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, size: int, fill, bg):
    font = pil_label_font(size)
    x, y = xy
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        w, h = right - left, bottom - top
    except (AttributeError, ValueError):
        w, h = len(text) * size // 2, size
    draw.rectangle([x, y, x + w + 4, y + h + 4], fill=bg)
    draw.text((x + 2, y + 2), text, font=font, fill=fill)


def write_route1_overlay(
    pil: Image.Image,
    kept_lines: List[Dict[str, Any]],
    filtered_ui: List[Dict[str, Any]],
    path: str,
):
    im = pil.copy().convert("RGB")
    dr = ImageDraw.Draw(im)
    fs = max(12, min(20, int(min(im.size) / 45)))

    # Draw filtered UI boxes first (gray dashed)
    for ui in filtered_ui:
        q = np.asarray(ui["quad"], dtype=np.float32)
        _draw_quad_outline(dr, q, color=(135, 135, 135), width=2, dashed=True)

    # Draw kept WuWa lines (green=OK, orange=CHECK, red=FAIL)
    for ln in kept_lines:
        ev = ln["eval"]
        status = ev["status"]
        color = (
            (30, 180, 60) if status == "OK"
            else ((235, 140, 20) if status == "CHECK" else (220, 40, 40))
        )
        q = np.asarray(ln["orig_quad"], dtype=np.float32)
        _draw_quad_outline(dr, q, color=color, width=3, dashed=False)
        lbl = "L%d [%s] %s" % (ln["line_index"] + 1, status, ev["text"][:32])
        lx = max(0, int(round(float(q[:, 0].min()))))
        ly = max(0, int(round(float(q[:, 1].min()))) - fs - 6)
        draw_label(dr, (lx, ly), lbl, size=fs, fill=(255, 255, 255), bg=color)

    im.save(path)


def write_route1_line_and_review_artifacts(
    kept_lines: List[Dict[str, Any]],
    out_dir: str,
    matcher: wf.Matcher,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Generate:
      - lines/line_XX.png & lines/_all_lines.png (rectified horizontal strips)
      - review/_needs_review.png (ONLY if any cell is CHECK or FAIL)
    Returns (all_lines_path_or_None, needs_review_path_or_None).
    """
    import wuwa_font as wf

    if not kept_lines:
        return None, None

    lines_dir = os.path.join(out_dir, "lines")
    os.makedirs(lines_dir, exist_ok=True)

    all_strips: List[Image.Image] = []
    review_tiles: List[Image.Image] = []

    for ln in kept_lines:
        li = ln["line_index"]
        ev = ln["eval"]
        strip = ln["crop_pil"].convert("RGB")
        cw, ch = strip.size
        # Upscale rectified strip so cell annotations are clearly readable
        scale = max(1.0, min(4.0, max(900.0 / max(1, cw), 72.0 / max(1, ch))))
        up_w = max(1, int(round(cw * scale)))
        up_h = max(1, int(round(ch * scale)))
        crop_up = strip.resize((up_w, up_h), Image.LANCZOS)

        title_h = 40
        canvas = Image.new("RGB", (max(up_w, 520), up_h + title_h), (255, 255, 255))
        canvas.paste(crop_up, (0, title_h))
        dr = ImageDraw.Draw(canvas)
        status_col = (
            (20, 140, 45) if ev["status"] == "OK"
            else ((210, 120, 0) if ev["status"] == "CHECK" else (200, 30, 30))
        )
        title = "L%d  %s (%s)  [%s]  prep=%s  |  %s" % (
            li + 1, ev["font_name"], ev["font"], ev["status"], ln["prep_used"], ev["text"]
        )
        dr.text((8, 9), title, font=wf.pil_label_font(18), fill=status_col)

        for evc in ev["cells"]:
            c = evc["cell"]
            x0 = int(round(c.x0 * scale))
            x1 = int(round((c.x1 + 1) * scale))
            y0 = int(round(c.y0 * scale)) + title_h
            y1 = int(round((c.y1 + 1) * scale)) + title_h
            color = (
                (30, 165, 60) if evc["status"] == "OK"
                else ((230, 140, 20) if evc["status"] == "CHECK" else (220, 40, 40))
            )
            dr.rectangle([x0, y0, x1, y1], outline=color, width=2)
            lbl = "%d:%s" % (c.index + 1, evc["top"]["label"] if evc["top"] else "?")
            dr.text((x0, max(title_h, y0 - 16)), lbl, font=wf.pil_label_font(14), fill=color)

            if evc["status"] != "OK":
                actual = wf.upscale_crop(c.mask, target_h=110, pad=8)
                timgs = []
                for cd in evc["cands"][:2]:
                    timgs.append(
                        wf.render_template_png(
                            matcher.entries[cd["idx"]],
                            matcher.masks[cd["idx"]],
                            out_size=120,
                        )
                    )
                tile = wf._render_cell_tile(evc, actual, timgs, 112, 112)
                review_tiles.append(tile)

        line_path = os.path.join(lines_dir, "line_%02d.png" % (li + 1))
        canvas.save(line_path)
        all_strips.append(canvas)

    all_lines_path: Optional[str] = None
    if all_strips:
        wmax = max(s.width for s in all_strips)
        hsum = sum(s.height for s in all_strips) + 8 * (len(all_strips) + 1)
        sheet = Image.new("RGB", (wmax + 16, hsum), (240, 240, 240))
        y = 8
        for s in all_strips:
            sheet.paste(s, (8, y))
            y += s.height + 8
        all_lines_path = os.path.abspath(os.path.join(lines_dir, "_all_lines.png"))
        sheet.save(all_lines_path)

    needs_review_path: Optional[str] = None
    if review_tiles:
        review_dir = os.path.join(out_dir, "review")
        os.makedirs(review_dir, exist_ok=True)
        cols = 3
        rows = (len(review_tiles) + cols - 1) // cols
        tw = max(t.width for t in review_tiles)
        th = max(t.height for t in review_tiles)
        sheet = Image.new(
            "RGB",
            (cols * (tw + 10) + 10, rows * (th + 10) + 10),
            (235, 235, 235),
        )
        for i, t in enumerate(review_tiles):
            r, c = divmod(i, cols)
            sheet.paste(t, (10 + c * (tw + 10), 10 + r * (th + 10)))
        needs_review_path = os.path.abspath(os.path.join(review_dir, "_needs_review.png"))
        sheet.save(needs_review_path)

    return all_lines_path, needs_review_path


# ----------------------------------------------------------------------------
# Reading-Order Sort & Report Assembly
# ----------------------------------------------------------------------------
def sort_lines_reading_order(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if len(lines) <= 1:
        return lines

    def _cy(ln):
        b = ln["orig_bbox"]
        return b[1] + 0.5 * b[3]

    def _cx(ln):
        b = ln["orig_bbox"]
        return b[0] + 0.5 * b[2]

    def _h(ln):
        return max(1.0, float(ln["orig_bbox"][3]))

    # Sort primarily by y, then bubble left-to-right within same horizontal band
    ordered = sorted(lines, key=lambda ln: (_cy(ln), _cx(ln)))
    for i in range(len(ordered) - 1):
        for j in range(i, -1, -1):
            a, b = ordered[j], ordered[j + 1]
            if abs(_cy(b) - _cy(a)) < 0.50 * min(_h(a), _h(b)) and _cx(b) < _cx(a):
                ordered[j], ordered[j + 1] = b, a
            else:
                break
    return ordered


def apply_document_font_voting(
    matcher: wf.Matcher,
    kept_lines: List[Dict[str, Any]],
) -> int:
    """
    Document-level soft font voting (--font-vote auto):
    Official in-game scenes rarely mix WuWa scripts. When an image has >=2 lines
    and a clear dominant font, gently break ties on short/ambiguous lines
    WITHOUT ever overriding a clear high-margin line (font_margin >= 0.08).
    Returns number of lines re-assigned.
    """
    import wuwa_font as wf

    if len(kept_lines) < 2:
        return 0

    weighted_sums: Dict[str, float] = {fid: 0.0 for fid in ls.WUWA_FONT_IDS}
    total_w = 0.0
    has_solid_anchor = False

    for ln in kept_lines:
        ev = ln["eval"]
        st = _line_stats(matcher, ln)
        if ev["status"] != "FAIL" or st["mean_score"] >= 0.78:
            has_solid_anchor = True
        status_mult = 1.5 if ev["status"] == "OK" else (1.0 if ev["status"] == "CHECK" else 0.4)
        w = float(st["n"]) * max(0.10, st["mean_score"] - 0.55) * status_mult
        fscores = ev.get("font_scores") or {}
        for fid in ls.WUWA_FONT_IDS:
            weighted_sums[fid] += w * float(fscores.get(fid, 0.0))
        total_w += w

    if not has_solid_anchor or total_w <= 1e-6:
        return 0

    doc_means = {fid: weighted_sums[fid] / total_w for fid in ls.WUWA_FONT_IDS}
    ranked_doc = sorted(doc_means.items(), key=lambda kv: -kv[1])
    doc_best, doc_best_sc = ranked_doc[0]
    doc_second_sc = ranked_doc[1][1] if len(ranked_doc) > 1 else 0.0
    if (doc_best_sc - doc_second_sc) < 0.03:
        return 0

    reassigned = 0
    for ln in kept_lines:
        ev = ln["eval"]
        cur_font = ev["font"]
        if cur_font == doc_best:
            continue
        fm = ev.get("font_margin")
        # Never override a clear high-margin line
        if fm is not None and fm >= 0.08:
            continue

        fscores = ev.get("font_scores") or {}
        cur_sc = float(fscores.get(cur_font, 0.0))
        cand_sc = float(fscores.get(doc_best, 0.0))
        # Only flip tie / near-tie ambiguous lines
        if cand_sc < cur_sc - 0.06:
            continue

        old_st = _line_stats(matcher, ln)
        cells = [evc["cell"] for evc in ev["cells"]]
        for idx, c in enumerate(cells):
            c.index = idx
        new_ev = wf.evaluate_line(
            matcher,
            cells,
            ev.get("line_h"),
            forced_font=None,
            font_hint=doc_best,
        )
        if not new_ev:
            continue
        new_scores = [c["top"]["score"] if c["top"] else 0.0 for c in new_ev["cells"]]
        new_mean = float(np.mean(new_scores)) if new_scores else 0.0
        if new_mean < old_st["mean_score"] - 0.04:
            continue

        # Re-apply conservative single-char / tiny-margin status guards
        n_new = len(new_ev["cells"])
        new_fm = new_ev.get("font_margin")
        if n_new == 1 and new_ev["status"] == "OK":
            if new_mean < 0.90 or (new_fm is not None and new_fm < 0.04):
                new_ev["status"] = "CHECK"
                new_ev["notes"].append("孤立单字形上下文不足，降级为 CHECK 需复核")
        elif n_new >= 2 and new_ev["status"] == "OK" and new_fm is not None and new_fm < 0.015:
            new_ev["status"] = "CHECK"
            new_ev["notes"].append("字体判定差距极小（%.3f），降级为 CHECK 需复核" % new_fm)

        new_ev["notes"].append("文档级字体投票辅助选定 %s（原 %s，fm=%.3f）" % (
            doc_best, cur_font, float(fm) if fm is not None else 0.0
        ))
        ln["eval"] = new_ev
        reassigned += 1

    return reassigned


def serialize_line(ln: Dict[str, Any], forced_font: Optional[str] = None) -> Dict[str, Any]:
    ev = ln["eval"]
    cells_json = []
    chars_json = []
    for evc in ev["cells"]:
        c = evc["cell"]
        top = evc["top"]
        bbox = [int(c.x0), int(c.y0), int(c.x1 - c.x0 + 1), int(c.y1 - c.y0 + 1)]
        cells_json.append({
            "index": c.index + 1,
            "bbox": bbox,
            "char": top["ch"] if top else None,
            "label": top["label"] if top else None,
            "variant": top["variant"] if top else None,
            "score": top["score"] if top else 0.0,
            "dice": top["dice"] if top else 0.0,
            "margin": evc["margin"],
            "status": evc["status"],
            "split": bool(c.split),
            "candidates": [
                {"label": cd["label"], "char": cd["ch"], "font": cd["font"], "score": cd["score"]}
                for cd in evc["cands"][:4]
            ],
        })
        # Calibrate probabilities using up to top 6 raw candidates so variant dedup keeps full top3
        prob, top3 = ls.calibrate_cell_candidates(evc["cands"][:6], top_k=3)
        chars_json.append({
            "pos": c.index + 1,
            "ch": top["ch"] if top else (top3[0]["ch"] if top3 else "?"),
            "label": top["label"] if top else (top3[0]["ch"] if top3 else "?"),
            "prob": prob,
            "top3": top3,
            "x_span": [int(c.x0), int(c.x1)],
            "bbox": bbox,
            "status": evc["status"],
        })

    cell_scores = [c["score"] for c in cells_json]
    cell_statuses = [c["status"] for c in cells_json]
    font_probs, wuwa_prob = ls.calibrate_line_fonts_and_wuwa_prob(
        font_scores=ev["font_scores"],
        selected_font=ev["font"],
        font_margin=ev["font_margin"],
        cell_scores=cell_scores,
        cell_statuses=cell_statuses,
        forced_font=forced_font,
    )

    q = np.asarray(ln["orig_quad"], dtype=np.float32)
    return {
        "line": ln["line_index"] + 1,
        "bbox": [int(v) for v in ln["orig_bbox"]],
        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in q],
        "font": ev["font"],
        "font_name": ev["font_name"],
        "font_scores": ev["font_scores"],
        "font_margin": ev["font_margin"],
        "font_probs": font_probs,
        "wuwa_prob": wuwa_prob,
        "text": ev["text"],
        "raw_text": ev["text"],
        "status": ev["status"],
        "notes": ev["notes"],
        "cells": cells_json,
        "chars": chars_json,
        "prep_used": ln["prep_used"],
        "ui_rec_raw": ln["ui_rec_raw"],
    }


# ----------------------------------------------------------------------------
# Shared Stage 1 + 2 + 3a Candidate Extraction (Reused by Route 1 & Route 2)
# ----------------------------------------------------------------------------
def rectify_and_filter_quads(
    ocr: RapidOCR,
    img_bgr: np.ndarray,
    quads_in: List[np.ndarray],
    img_w: int,
    img_h: int,
    filter_ui_mode: str = "auto",
    pad_x_frac: float = PAD_X_FRAC,
    pad_y_frac: float = PAD_Y_FRAC,
    pad_x_max: float = 14.0,
    pad_y_max: float = 10.0,
    min_raw_side: float = MIN_RAW_BOX_SIDE,
    min_raw_area: float = MIN_RAW_BOX_AREA,
    max_scale: float = 4.0,
    max_out_w: int = 4096,
    merge_collinear: bool = True,
    ui_retry_max_aspect: float = 10.0,
    preserve_portrait: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, float, float]:
    """
    Rectify raw quads, run batch RapidOCR UI pre-filtering (CJK & obvious English),
    and optionally merge surviving collinear fragments.
    Returns (cand_items, ui_filtered, merged_count, t_rectify_ms, t_ui_filter_ms).
    """
    t_rectify = 0.0
    t_ui_filter = 0.0
    merged_count = 0

    t1 = time.perf_counter()
    rect_items: List[Dict[str, Any]] = []
    for q in quads_in:
        r = pad_and_rectify_quad(
            img_bgr,
            q,
            pad_x_frac=pad_x_frac,
            pad_y_frac=pad_y_frac,
            pad_x_max=pad_x_max,
            pad_y_max=pad_y_max,
            min_raw_side=min_raw_side,
            min_raw_area=min_raw_area,
            max_scale=max_scale,
            max_out_w=max_out_w,
            preserve_portrait=preserve_portrait,
        )
        if r is not None:
            rect_items.append(r)
    t_rectify += (time.perf_counter() - t1) * 1000.0

    if not rect_items:
        return [], [], 0, t_rectify, t_ui_filter

    t2 = time.perf_counter()
    # Paddle's horizontal recognizer cannot assess a vertical crop before
    # orientation selection. Leave those to Route 2's neural UI gate.
    ui_items = rect_items
    if preserve_portrait:
        ui_items = []
        for r in rect_items:
            if r["raw_h"] > 1.45 * r["raw_w"]:
                r.update(rec_text="", rec_score=0.0, rec_rot180=False)
            else:
                ui_items.append(r)
    recs = run_rapid_rec_batch(
        ocr, [r["crop_bgr"] for r in ui_items], ui_retry_max_aspect=ui_retry_max_aspect
    )
    for r, (rtxt, rsc, rrot) in zip(ui_items, recs):
        r["rec_text"] = rtxt
        r["rec_score"] = rsc
        r["rec_rot180"] = rrot

    non_ui_items: List[Dict[str, Any]] = []
    local_ui: List[Dict[str, Any]] = []
    for r in rect_items:
        if filter_ui_mode == "auto" and is_cjk_ui_text(r["rec_text"], r["rec_score"]):
            local_ui.append({
                "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in r["quad"]],
                "bbox": quad_to_bbox(r["quad"], img_w, img_h),
                "rec_text": r["rec_text"],
                "rec_score": round(float(r["rec_score"]), 4),
                "reason": "cjk_ui",
            })
        elif filter_ui_mode == "auto" and is_obvious_english_ui(r["rec_text"], r["rec_score"]):
            local_ui.append({
                "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in r["quad"]],
                "bbox": quad_to_bbox(r["quad"], img_w, img_h),
                "rec_text": r["rec_text"],
                "rec_score": round(float(r["rec_score"]), 4),
                "reason": "standard_ui_fast",
            })
        else:
            non_ui_items.append(r)
    t_ui_filter += (time.perf_counter() - t2) * 1000.0

    if not non_ui_items or not merge_collinear:
        return non_ui_items, local_ui, 0, t_rectify, t_ui_filter

    merged_quads, m_cnt = merge_collinear_quads([r["quad"] for r in non_ui_items])
    merged_count += m_cnt

    t1b = time.perf_counter()
    final_items: List[Dict[str, Any]] = []
    if m_cnt == 0:
        final_items = non_ui_items
    else:
        for mq in merged_quads:
            matched = None
            for r in non_ui_items:
                if np.allclose(r["quad"], mq, atol=0.5):
                    matched = r
                    break
            if matched is not None:
                final_items.append(matched)
            else:
                nr = pad_and_rectify_quad(
                    img_bgr,
                    mq,
                    pad_x_frac=pad_x_frac,
                    pad_y_frac=pad_y_frac,
                    pad_x_max=pad_x_max,
                    pad_y_max=pad_y_max,
                    min_raw_side=min_raw_side,
                    min_raw_area=min_raw_area,
                    max_scale=max_scale,
                    max_out_w=max_out_w,
                    preserve_portrait=preserve_portrait,
                )
                if nr is not None:
                    nr["needs_rec"] = True
                    final_items.append(nr)
    t_rectify += (time.perf_counter() - t1b) * 1000.0

    need_rec_items = [it for it in final_items if it.get("needs_rec")]
    if need_rec_items:
        t2b = time.perf_counter()
        mrecs = run_rapid_rec_batch(
            ocr, [it["crop_bgr"] for it in need_rec_items], ui_retry_max_aspect=ui_retry_max_aspect
        )
        for it, (rtxt, rsc, rrot) in zip(need_rec_items, mrecs):
            it["rec_text"] = rtxt
            it["rec_score"] = rsc
            it["rec_rot180"] = rrot
        t_ui_filter += (time.perf_counter() - t2b) * 1000.0

    return final_items, local_ui, merged_count, t_rectify, t_ui_filter


def _is_single_glyph_column(quads: List[np.ndarray], w: int, h: int) -> bool:
    """Only collapse a standalone sign, never a page of horizontal lines."""
    if h <= 1.45 * w or len(quads) < 3:
        return False
    boxes = np.array([quad_to_bbox(q, w, h) for q in quads])
    if np.any(boxes[:, 2] > 1.8 * boxes[:, 3]):
        return False
    # Ignore tiny punctuation or duplicate fragments of a larger glyph.
    boxes = boxes[boxes[:, 2] >= 0.5 * np.median(boxes[:, 2])]
    if len(boxes) < 3:
        return False
    x, y, bw, bh = boxes.T
    mid = np.median(bw)
    return bool(
        mid >= 0.18 * w and bw.max() <= 1.75 * mid and bh.max() <= 2.6 * mid
        and np.ptp(x + 0.5 * bw) <= 0.85 * mid
        and (y + bh).max() - y.min() >= 0.60 * h
        and np.count_nonzero(np.diff(np.sort(y + 0.5 * bh)) >= 0.50 * mid) >= 2
    )


def extract_candidates(
    pil: Image.Image,
    img_bgr: np.ndarray,
    filter_ui_mode: str = "auto",
    pad_x_frac: float = PAD_X_FRAC,
    pad_y_frac: float = PAD_Y_FRAC,
    pad_x_max: float = 14.0,
    pad_y_max: float = 10.0,
    single_line_banner_only: bool = False,
    enable_low_contrast_rescue: bool = False,
    ui_retry_max_aspect: float = 10.0,
    preserve_portrait: bool = False,
) -> Dict[str, Any]:
    """
    Run Stage 1 (RapidOCR detection + CLAHE/invert rescue + collinear merging +
    tight banner crop protection), Stage 2 (4-point perspective rectification), and
    Stage 3a (batch PaddleOCR rec + conservative CJK / obvious-English UI filter).

    Shared cleanly between Route 1 (template matching) and Route 2 (ONNX neural).
    `enable_low_contrast_rescue=False` preserves 100% Route 1 default behavior.
    """
    W, H = pil.size
    ocr = get_ocr_engine()

    t_detect = 0.0
    t_rectify = 0.0
    t_ui_filter = 0.0
    merged_count = 0
    ui_filtered_boxes: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    raw_quads, rescue_pass = detect_text_quads(ocr, img_bgr)
    t_detect += (time.perf_counter() - t0) * 1000.0
    raw_boxes_count = len(raw_quads)
    if preserve_portrait and _is_single_glyph_column(raw_quads, W, H):
        # Use the entire sign, since the detector may only see parts of glyphs.
        merged_count = raw_boxes_count - 1
        raw_quads = [_bbox_to_quad([0, 0, W - 1, H - 1])]
        rescue_pass = "vertical_column"

    def _process_raw_quads(quads_in: List[np.ndarray]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        nonlocal t_rectify, t_ui_filter, merged_count
        items, local_ui, m_cnt, dt_r, dt_u = rectify_and_filter_quads(
            ocr=ocr,
            img_bgr=img_bgr,
            quads_in=quads_in,
            img_w=W,
            img_h=H,
            filter_ui_mode=filter_ui_mode,
            pad_x_frac=pad_x_frac,
            pad_y_frac=pad_y_frac,
            pad_x_max=pad_x_max,
            pad_y_max=pad_y_max,
            ui_retry_max_aspect=ui_retry_max_aspect,
            preserve_portrait=preserve_portrait,
        )
        t_rectify += dt_r
        t_ui_filter += dt_u
        merged_count += m_cnt
        return items, local_ui

    cand_items, ui_pass1 = _process_raw_quads(raw_quads)
    ui_filtered_boxes.extend(ui_pass1)

    all_raw_quads: List[np.ndarray] = list(raw_quads)
    if enable_low_contrast_rescue:
        # Strong CLAHE can merge edge clutter into an already detected tight banner.
        # Still rescue empty crops and mixed UI / dark-paper pages.
        tight_banner = (
            max(W, H) <= 420 and min(W, H) <= 160
            and not ui_filtered_boxes
            and any(it["raw_w"] >= 0.60 * max(W, H) for it in cand_items)
        )
        if (
            raw_quads and rescue_pass is None and not tight_banner
            and (len(ui_filtered_boxes) >= 2 or len(cand_items) <= 2)
        ):
            t0r = time.perf_counter()
            existing_all = list(raw_quads) + [it["quad"] for it in cand_items]
            ui_q_list = [np.asarray(u["quad"], dtype=np.float32) for u in ui_filtered_boxes]
            new_quads = rescue_new_quads_strong_clahe(
                ocr,
                img_bgr,
                existing_all,
                ui_quads=ui_q_list,
                max_new=STRONG_CLAHE_MAX_NEW_BOXES,
            )
            t_detect += (time.perf_counter() - t0r) * 1000.0
            if new_quads:
                rescue_pass = "strong_clahe_rescue"
                raw_boxes_count += len(new_quads)
                all_raw_quads.extend(new_quads)
                new_cands, ui_pass2 = _process_raw_quads(new_quads)
                cand_items.extend(new_cands)
                ui_filtered_boxes.extend(ui_pass2)
    elif raw_quads and not cand_items and rescue_pass is None:
        t0r = time.perf_counter()
        new_quads = rescue_new_quads_clahe(ocr, img_bgr, raw_quads)
        t_detect += (time.perf_counter() - t0r) * 1000.0
        if new_quads:
            rescue_pass = "clahe_mixed"
            raw_boxes_count += len(new_quads)
            all_raw_quads.extend(new_quads)
            new_cands, ui_pass2 = _process_raw_quads(new_quads)
            cand_items.extend(new_cands)
            ui_filtered_boxes.extend(ui_pass2)

    # Tight banner crop protection (W/H >= 3.2, ui_filtered == 0, >=3 spanning fragments)
    if (
        (float(W) / max(1.0, float(H))) >= 3.2
        and len(ui_filtered_boxes) == 0
        and len(cand_items) >= 3
    ):
        all_ys = np.concatenate([it["quad"][:, 1] for it in cand_items])
        y_cov = (float(all_ys.max()) - float(all_ys.min())) / max(1.0, float(H))
        banner_ok = y_cov >= 0.55
        if banner_ok and single_line_banner_only:
            # For single-line CTC recognizers, only collapse into a whole-image banner
            # when fragments lie on ONE horizontal band (not stacked multi-line / mixed-height logos).
            hs = [float(it["quad"][:, 1].max() - it["quad"][:, 1].min()) for it in cand_items]
            cys = [float(it["quad"][:, 1].mean()) for it in cand_items]
            med_h = float(np.median(hs)) if hs else 0.0
            cy_spread = (max(cys) - min(cys)) if cys else float(H)
            if med_h < 0.40 * float(H) or cy_spread > 0.28 * float(H):
                banner_ok = False
        if banner_ok:
            t_bn0 = time.perf_counter()
            scale_bn = min(1.0, 180.0 / float(max(1, H))) if H > 200 else (
                min(3.0, TARGET_MIN_STRIP_H / float(max(8, H))) if H < TARGET_MIN_STRIP_H else 1.0
            )
            bw_out = max(16, int(round(W * scale_bn)))
            bh_out = max(12, int(round(H * scale_bn)))
            banner_pil = pil.resize((bw_out, bh_out), Image.LANCZOS) if scale_bn != 1.0 else pil.copy()
            banner_bgr = cv2.cvtColor(np.asarray(banner_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            banner_q = np.array([[0.0, 0.0], [W - 1.0, 0.0], [W - 1.0, H - 1.0], [0.0, H - 1.0]], dtype=np.float32)
            dst_bn = np.array([[0.0, 0.0], [bw_out - 1.0, 0.0], [bw_out - 1.0, bh_out - 1.0], [0.0, bh_out - 1.0]], dtype=np.float32)
            banner_rect = {
                "quad": banner_q,
                "padded_quad": banner_q,
                "crop_bgr": banner_bgr,
                "crop_pil": banner_pil,
                "M": cv2.getPerspectiveTransform(banner_q, dst_bn),
                "M_inv": cv2.getPerspectiveTransform(dst_bn, banner_q),
                "scale": scale_bn,
                "raw_w": float(W),
                "raw_h": float(H),
                "rec_text": "",
                "rec_score": 0.0,
                "rec_rot180": False,
                "is_whole_banner": True,
            }
            t_rectify += (time.perf_counter() - t_bn0) * 1000.0
            cand_items = [banner_rect]

    if len(cand_items) > 4:
        def _cand_priority(it: Dict[str, Any]) -> Tuple[int, float]:
            rw = float(it.get("raw_w", 1.0))
            rh = float(it.get("raw_h", 1.0))
            horiz = 1 if (rw >= rh * 1.15) else 0
            return (horiz, rw * rh)
        cand_items.sort(key=_cand_priority, reverse=True)

    return {
        "cand_items": cand_items,
        "ui_filtered_boxes": ui_filtered_boxes,
        "raw_quads": all_raw_quads,
        "raw_boxes": raw_boxes_count,
        "rescue_pass": rescue_pass,
        "merged_fragments": merged_count,
        "timing_ms": {
            "detect": t_detect,
            "rectify": t_rectify,
            "ui_filter": t_ui_filter,
        },
    }


# ----------------------------------------------------------------------------
# Main Route 1 Pipeline
# ----------------------------------------------------------------------------
def decode_route1(
    image_path: str,
    out_dir: Optional[str] = None,
    detect_mode: str = "auto",
    filter_ui_mode: str = "auto",
    font: str = "auto",
    font_vote_mode: str = "auto",
    save_debug: bool = False,
) -> Dict[str, Any]:
    import wuwa_font as wf

    t_start = time.perf_counter()
    t_detect = 0.0
    t_rectify = 0.0
    t_ui_filter = 0.0
    t_decode = 0.0

    meta, matcher = get_wuwa_matcher()
    forced_font = wf.resolve_font_id(meta, font)

    pil = wf.load_rgb(image_path)
    W, H = pil.size
    img_bgr = cv2.cvtColor(np.asarray(pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.abspath(out_dir or os.path.join(os.getcwd(), "wuwa_out", stem))
    os.makedirs(out_dir, exist_ok=True)
    debug_dir = os.path.join(out_dir, "debug") if save_debug else None
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    raw_boxes_count = 0
    ui_filtered_boxes: List[Dict[str, Any]] = []
    dropped_boxes: List[Dict[str, Any]] = []
    kept_lines: List[Dict[str, Any]] = []
    candidate_boxes_count = 0
    fallback_used = False
    rescue_pass: Optional[str] = None
    merged_count = 0
    budget_skipped = 0

    if detect_mode == "none":
        t0 = time.perf_counter()
        raw_kept, _ = run_whole_image_upstream(pil, matcher, forced_font)
        for ln in raw_kept:
            keep, reason = filter_decoded_line_noise(
                matcher, ln, "", 0.0, filter_ui_mode="off", forced_font=forced_font
            )
            if keep:
                kept_lines.append(ln)
            else:
                st = _line_stats(matcher, ln)
                dropped_boxes.append({
                    "bbox": ln["orig_bbox"],
                    "font": ln["eval"]["font"],
                    "text": ln["eval"]["text"],
                    "mean_score": round(st["mean_score"], 4),
                    "status": ln["eval"]["status"],
                    "reason": reason,
                })
        t_decode += (time.perf_counter() - t0) * 1000.0
        backend = "none"
    else:
        backend = "rapidocr"
        ext = extract_candidates(pil, img_bgr, filter_ui_mode=filter_ui_mode)
        cand_items = ext["cand_items"]
        ui_filtered_boxes.extend(ext["ui_filtered_boxes"])
        raw_boxes_count = ext["raw_boxes"]
        rescue_pass = ext["rescue_pass"]
        merged_count = ext["merged_fragments"]
        t_detect += ext["timing_ms"]["detect"]
        t_rectify += ext["timing_ms"]["rectify"]
        t_ui_filter += ext["timing_ms"]["ui_filter"]

        candidate_boxes_count = len(cand_items)
        decode_loop_start = time.perf_counter()

        # ---- Stage 3b + Stage 4: Latin UI Cross-Check & Multi-Prep Decoding ----
        for ci, item in enumerate(cand_items):
            # Hard per-image time budget (always process at least 1 box)
            if ci > 0 and (time.perf_counter() - decode_loop_start) >= DECODE_TIME_BUDGET_SEC:
                budget_skipped = len(cand_items) - ci
                break

            if debug_dir:
                item["crop_pil"].save(os.path.join(debug_dir, "cand_%02d_rect.png" % (ci + 1)))

            rec_txt = item.get("rec_text", "")
            rec_sc = float(item.get("rec_score", 0.0))

            # Rule B fast path: obvious prose already dropped in _process_raw_quads; for remaining
            # high-confidence ALL-CAPS / short ASCII strings, run fast ~10ms coarse check first!
            if filter_ui_mode == "auto" and is_high_conf_ascii_ui_candidate(rec_txt, rec_sc):
                t_ui0 = time.perf_counter()
                if is_obvious_english_ui(rec_txt, rec_sc):
                    ui_reason = "standard_ui_fast"
                else:
                    ui_reason = fast_coarse_wuwa_check(matcher, item["crop_pil"], rec_txt, rec_sc, forced_font)
                t_ui_filter += (time.perf_counter() - t_ui0) * 1000.0
                if ui_reason is not None:
                    ui_filtered_boxes.append({
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in item["quad"]],
                        "bbox": quad_to_bbox(item["quad"], W, H),
                        "rec_text": rec_txt,
                        "rec_score": round(rec_sc, 4),
                        "reason": ui_reason,
                    })
                    continue

                # Survived fast coarse check -> run lean single-orientation decode (matching
                # the orientation that produced rec >= 0.85, so 180-deg digitaltube works cleanly
                # without wasting 180-deg / perspective rescales on upright English UI headers!)
                t_dec0 = time.perf_counter()
                use_rot = bool(item.get("rec_rot180", False))
                eval_pil = item["crop_pil"].transpose(Image.ROTATE_180) if use_rot else item["crop_pil"]
                wuwa_cand = _decode_strip_multi_prep_one_orient(
                    matcher, eval_pil, forced_font=forced_font, quick_only=True
                )
                if wuwa_cand is not None:
                    wuwa_cand["rotated_180"] = use_rot
                    if use_rot:
                        wuwa_cand["prep_used"] = wuwa_cand["prep_used"] + "_rot180"
                    wuwa_cand["crop_pil"] = eval_pil
                t_decode += (time.perf_counter() - t_dec0) * 1000.0
                t_ui1 = time.perf_counter()
                ui_reason2 = should_filter_as_standard_ui(matcher, rec_txt, rec_sc, wuwa_cand, forced_font)
                t_ui_filter += (time.perf_counter() - t_ui1) * 1000.0
                if ui_reason2 is not None:
                    ui_filtered_boxes.append({
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in item["quad"]],
                        "bbox": quad_to_bbox(item["quad"], W, H),
                        "rec_text": rec_txt,
                        "rec_score": round(rec_sc, 4),
                        "reason": ui_reason2,
                    })
                    continue
            else:
                t_dec0 = time.perf_counter()
                wuwa_cand = decode_strip_multi_prep(
                    matcher, item["crop_pil"], forced_font=forced_font, allow_rot180=True,
                    total_candidates=candidate_boxes_count,
                )
                t_decode += (time.perf_counter() - t_dec0) * 1000.0

            if wuwa_cand is None or not wuwa_cand["lines"]:
                dropped_boxes.append({
                    "bbox": quad_to_bbox(item["quad"], W, H),
                    "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in item["quad"]],
                    "reason": "no_lines_decoded",
                    "ui_rec_raw": {"text": rec_txt, "score": round(rec_sc, 4)},
                })
                continue

            # Keep verified lines, filtering pure noise & non-wiki ordinary HUD digits
            strip_pil = wuwa_cand["crop_pil"]
            rot180 = bool(wuwa_cand.get("rotated_180", False))
            sw, sh = strip_pil.size
            sub_lines = wuwa_cand["lines"]

            for sli, ln in enumerate(sub_lines):
                keep, reason = filter_decoded_line_noise(
                    matcher, ln, rec_txt, rec_sc, filter_ui_mode, forced_font
                )
                if not keep:
                    if reason == "standard_ui_digits":
                        ui_filtered_boxes.append({
                            "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in item["quad"]],
                            "bbox": quad_to_bbox(item["quad"], W, H),
                            "rec_text": rec_txt,
                            "rec_score": round(rec_sc, 4),
                            "reason": reason,
                        })
                    else:
                        st = _line_stats(matcher, ln)
                        dropped_boxes.append({
                            "bbox": quad_to_bbox(item["quad"], W, H),
                            "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in item["quad"]],
                            "font": ln["eval"]["font"],
                            "text": ln["eval"]["text"],
                            "mean_score": round(st["mean_score"], 4),
                            "status": ln["eval"]["status"],
                            "reason": reason,
                            "ui_rec_raw": {"text": rec_txt, "score": round(rec_sc, 4)},
                        })
                    continue

                if len(sub_lines) == 1:
                    orig_quad = item["quad"] if not rot180 else np.array(
                        [item["quad"][2], item["quad"][3], item["quad"][0], item["quad"][1]],
                        dtype=np.float32,
                    )
                    line_crop = strip_pil
                else:
                    orig_quad = map_strip_box_to_orig_quad(
                        item["M_inv"], ln["x0"], ln["y0"], ln["x1"], ln["y1"], sw, sh, rotated_180=rot180
                    )
                    pad_l = 6
                    ly0 = max(0, ln["y0"] - pad_l)
                    ly1 = min(sh - 1, ln["y1"] + pad_l)
                    line_crop = strip_pil.crop((0, ly0, sw, ly1 + 1))
                    for evc in ln["eval"]["cells"]:
                        c = evc["cell"]
                        c.y0 -= ly0
                        c.y1 -= ly0

                ln["orig_quad"] = orig_quad
                ln["orig_bbox"] = quad_to_bbox(orig_quad, W, H)
                ln["crop_pil"] = line_crop
                ln["prep_used"] = wuwa_cand["prep_used"]
                ln["ui_rec_raw"] = {"text": rec_txt, "score": round(rec_sc, 4)}
                ln["ink"] = wuwa_cand["ink"]
                kept_lines.append(ln)

        # ---- Stage 4b: Cross-line dominant-OK clutter filtering ----
        kept_lines, clutter_dropped = filter_clutter_against_dominant_ok(matcher, kept_lines)
        dropped_boxes.extend(clutter_dropped)

        # ---- Stage 4c: Optional document-level soft font voting ----
        if forced_font is None and font_vote_mode == "auto" and len(kept_lines) >= 2:
            apply_document_font_voting(matcher, kept_lines)

        # ---- Stage 5: Graceful Fallback (--detect auto) ----
        if detect_mode == "auto":
            has_non_fail = any(ln["eval"]["status"] != "FAIL" for ln in kept_lines)
            should_try_fallback = (raw_boxes_count == 0) or (
                (not has_non_fail) and len(ui_filtered_boxes) == 0 and budget_skipped == 0
            )
            if should_try_fallback:
                t_fb0 = time.perf_counter()
                _, flat_info = wf.ink_mask_from_image(pil, roi=None, prep="flat")
                clean_flat = (
                    flat_info.get("border_uniformity", 0.0) >= 0.72
                    and not flat_info.get("complex_bg", True)
                )
                if raw_boxes_count == 0 or clean_flat:
                    fb_raw, _ = run_whole_image_upstream(pil, matcher, forced_font)
                    fb_kept = []
                    for ln in fb_raw:
                        keep, _ = filter_decoded_line_noise(
                            matcher, ln, "", 0.0, filter_ui_mode="off", forced_font=forced_font
                        )
                        if keep:
                            ln["prep_used"] = "fallback_" + ln["prep_used"]
                            fb_kept.append(ln)
                    if fb_kept and (
                        not kept_lines
                        or any(ln["eval"]["status"] != "FAIL" for ln in fb_kept)
                    ):
                        kept_lines = fb_kept
                        fallback_used = True
                t_decode += (time.perf_counter() - t_fb0) * 1000.0

    # ---- Reading Order & Numbering ----
    kept_lines = sort_lines_reading_order(kept_lines)
    for li, ln in enumerate(kept_lines):
        ln["line_index"] = li
        for idx, evc in enumerate(ln["eval"]["cells"]):
            evc["cell"].index = idx
            evc["cell"].line = li

    # ---- Overall Status & Text ----
    if not kept_lines:
        overall_status = "EMPTY"
        full_text = ""
    else:
        overall_status = "OK"
        for ln in kept_lines:
            st = ln["eval"]["status"]
            if wf.STATUS_RANK[st] > wf.STATUS_RANK[overall_status]:
                overall_status = st
        full_text = "\n".join(ln["eval"]["text"] for ln in kept_lines)

    # ---- Write Artifacts ----
    overlay_path = os.path.abspath(os.path.join(out_dir, "overlay.png"))
    write_route1_overlay(pil, kept_lines, ui_filtered_boxes, overlay_path)
    all_lines_path, needs_review_path = write_route1_line_and_review_artifacts(
        kept_lines, out_dir, matcher
    )

    if debug_dir:
        for ln in kept_lines:
            ink_arr = ln.get("ink")
            if ink_arr is not None:
                im_m = Image.fromarray((ink_arr * 255).clip(0, 255).astype(np.uint8))
                im_m.save(os.path.join(debug_dir, "line_%02d_mask.png" % (ln["line_index"] + 1)))
        with open(os.path.join(debug_dir, "dropped_noise.json"), "w", encoding="utf-8") as f:
            json.dump(dropped_boxes, f, ensure_ascii=False, indent=2)

    total_ms = (time.perf_counter() - t_start) * 1000.0

    report: Dict[str, Any] = {
        "pipeline": "route1",
        "lattice_version": ls.LATTICE_SCHEMA_VERSION,
        "image": os.path.abspath(image_path),
        "image_size": [W, H],
        "timing_ms": {
            "total": round(total_ms, 2),
            "detect": round(t_detect, 2),
            "rectify": round(t_rectify, 2),
            "ui_filter": round(t_ui_filter, 2),
            "decode": round(t_decode, 2),
        },
        "detection": {
            "backend": backend,
            "raw_boxes": raw_boxes_count,
            "ui_filtered": len(ui_filtered_boxes),
            "candidate_boxes": candidate_boxes_count,
            "fallback_used": fallback_used,
            "rescue_pass": rescue_pass,
            "merged_fragments": merged_count,
            "budget_skipped": budget_skipped,
        },
        "overall_status": overall_status,
        "text": full_text,
        "lines": [serialize_line(ln, forced_font=forced_font) for ln in kept_lines],
        "filtered_ui_boxes": ui_filtered_boxes,
        "dropped_boxes": dropped_boxes,
        "artifacts": {
            "overlay": overlay_path,
            "all_lines": all_lines_path,
            "needs_review": needs_review_path,
        },
    }

    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


# ----------------------------------------------------------------------------
# Concise Token-Efficient Stdout Summary & CLI
# ----------------------------------------------------------------------------
def print_concise_summary(report: Dict[str, Any], out_dir: str):
    det = report["detection"]
    tm = report["timing_ms"]
    print(
        "[Route1] status=%s | lines=%d | boxes=%d (ui_filtered=%d, cands=%d, fallback=%s) | %.0fms"
        % (
            report["overall_status"],
            len(report["lines"]),
            det["raw_boxes"],
            det["ui_filtered"],
            det["candidate_boxes"],
            str(det["fallback_used"]).lower(),
            tm["total"],
        )
    )
    print(ls.format_lattice_for_agent(report))
    art = report["artifacts"]
    print("  out=%s" % os.path.abspath(out_dir))
    print(
        "  artifacts: report.json | overlay=%s | all_lines=%s | needs_review=%s"
        % (
            os.path.basename(art["overlay"]),
            "lines/_all_lines.png" if art["all_lines"] else "none",
            "review/_needs_review.png" if art["needs_review"] else "none",
        )
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="WuWaFontOCR Route 1 (RapidOCR Detect + Rectify + UI Filter + Upstream Match)"
    )
    sub = parser.add_subparsers(dest="cmd")

    p_dec = sub.add_parser("decode", help="Detect, rectify, filter UI, and decode WuWa fonts")
    p_dec.add_argument("image", help="Input image path")
    p_dec.add_argument("--out", default=None, help="Output directory")
    p_dec.add_argument(
        "--detect",
        choices=["auto", "ocr", "none"],
        default="auto",
        help="Detection mode: auto (RapidOCR + graceful fallback), ocr (RapidOCR only), none (upstream whole-image)",
    )
    p_dec.add_argument(
        "--filter-ui",
        choices=["auto", "off"],
        default="auto",
        help="Conservative normal-UI text filter (default: auto)",
    )
    p_dec.add_argument(
        "--font",
        default="auto",
        help="auto or font id (solaris/ragunna/septimont/lahai-roi/federation/digitaltube/oldfont)",
    )
    p_dec.add_argument(
        "--font-vote",
        choices=["auto", "off"],
        default="auto",
        help="Document-level soft font voting across >=2 lines when --font auto (default: auto)",
    )
    p_dec.add_argument(
        "--save-debug",
        action="store_true",
        help="Save rectified candidate crops, ink masks, and dropped_noise.json under <out>/debug/",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    # Ensure UTF-8 stdout on Windows PowerShell / redirected pipes
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cmd != "decode":
        parser.print_help()
        return 1

    if not os.path.exists(args.image):
        print("Error: image not found: %s" % args.image, file=sys.stderr)
        return 2

    stem = os.path.splitext(os.path.basename(args.image))[0]
    out_dir = args.out or os.path.join(os.getcwd(), "wuwa_out", stem)
    report = decode_route1(
        image_path=args.image,
        out_dir=out_dir,
        detect_mode=args.detect,
        filter_ui_mode=args.filter_ui,
        font=args.font,
        font_vote_mode=args.font_vote,
        save_debug=args.save_debug,
    )
    print_concise_summary(report, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
