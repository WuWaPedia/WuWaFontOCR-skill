#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WuWaFontOCR Route 2: RapidOCR Detection + Perspective Rectification +
Conservative UI Filtering (reused directly from Route 1) +
Neural ONNX Font Router (`font_cls.onnx`) & Specialist CTC Recognizers (`rec_<font>.onnx`) +
Temperature Scaling + Safe OOD Guard + Partial-Model Fallback to Route 1.

CLI:
  python src/route2_ocr.py decode <IMAGE> --out <OUT_DIR>
      [--models-dir models] [--font auto|ID] [--font-vote auto|off]
      [--detect auto|ocr|none] [--filter-ui auto|off]
      [--micro-text auto|on|off] [--split-paragraphs auto|on|off] [--save-debug]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

try:
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageDraw
except ImportError as _imp_err:
    raise SystemExit(
        f"缺少 Route 2.5 OCR 依赖 ({_imp_err})。\n"
        f"请先安装完整依赖：pip install -r \"{Path(__file__).resolve().parent.parent / 'requirements.txt'}\"\n"
        f"（若暂不安装 onnxruntime / rapidocr，可回退调用 scripts/wuwa_font.py decode / slice。）"
    ) from _imp_err

# ----------------------------------------------------------------------------
# Import Route 1, Lattice Schema, Upstream, and vocab cleanly
# ----------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
UPSTREAM_SCRIPTS = REPO_ROOT / "upstream" / "scripts"
TRAINING_DIR = REPO_ROOT / "training"

for _p in (SRC_DIR, UPSTREAM_SCRIPTS, TRAINING_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lattice_schema as ls  # noqa: E402
import route1_ocr as r1  # noqa: E402
import vocab as tv  # noqa: E402

if TYPE_CHECKING:
    import wuwa_font as wf

ASSETS_DIR = (REPO_ROOT / "assets") if (REPO_ROOT / "assets" / "fonts.json").exists() else (REPO_ROOT / "upstream" / "assets")
STATUS_RANK = {"OK": 0, "CHECK": 1, "FAIL": 2}


@lru_cache(maxsize=1)
def _load_meta() -> Dict[str, Any]:
    return json.loads((ASSETS_DIR / "fonts.json").read_text(encoding="utf-8"))


def _resolve_font_id(meta: Dict[str, Any], value: str) -> Optional[str]:
    if not value or value == "auto":
        return None
    key = value.strip().lower()
    if key == "lahai":
        key = "lahai-roi"
    for font in meta["fonts"]:
        if key in (font["id"].lower(), font["name"].lower(), font["en"].lower()):
            return font["id"]
    choices = ", ".join(font["id"] for font in meta["fonts"])
    raise SystemExit(f"未知 --font {value}；可选：auto, {choices}")


def _load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        # Match upstream's white matte for transparent PNGs and palette images.
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg = Image.new("RGBA", im.size, "white")
            return Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
        return im.convert("RGB")


# ----------------------------------------------------------------------------
# Constants & Calibrated Thresholds
# ----------------------------------------------------------------------------
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
ROUTER_UI_DROP_THRESH = 0.75
ROUTER_OOD_DROP_THRESH = 0.72
ROUTER_MIN_WUWA_PROB = 0.42
DUAL_RUN_TOP1_THRESH = 0.85
DUAL_RUN_MARGIN_THRESH = 0.25
WIDE_ROUTER_ASPECT = 6.5

# Keep Route 1's proven tight rectification padding so bezels/borders never bleed into CTC edges
R2_PAD_X_FRAC = r1.PAD_X_FRAC
R2_PAD_Y_FRAC = r1.PAD_Y_FRAC
R2_PAD_X_MAX = 14.0
R2_PAD_Y_MAX = 10.0

CHAR_OK_PROB = 0.90
CHAR_OK_MARGIN = 0.15
CHAR_CHECK_PROB = 0.55

LINE_OK_WUWA_PROB = 0.75
LINE_OK_FONT_PROB = 0.70
LINE_OK_MEAN_PROB = 0.95
SINGLE_CHAR_OK_PROB = 0.92
SINGLE_CHAR_OK_WUWA = 0.85

# Neural clutter suppression (strictly calibrated on val_calib_real)
CLUTTER_MIN_MEAN_PROB_AUTO = 0.58
CLUTTER_MIN_MEAN_PROB_FORCED = 0.45
UI_POST_ASCII_SCORE = 0.85
UI_POST_ASCII_MAX_MEANP = 0.90
UI_POST_SHORT_SCORE = 0.96
UI_POST_SHORT_MAX_MEANP = 0.92
NESTED_CONTAIN_THR = 0.70
NESTED_AREA_RATIO = 1.60

ROT180_TRIGGER_MEAN = 0.65
ROT180_MIN_GAIN = 0.12
ROT180_MIN_SCORE = 0.70

REC_MIN_W = 64
REC_MAX_W = 640
REC_ALIGN = 4
REC_STRIDE = 4

# Route 2.5 sliding-window long-line CTC stitching parameters
LONG_LINE_SLIDING_AR = 14.0
LONG_LINE_ALWAYS_STITCH_AR = 18.0
LONG_LINE_WIN_ASPECT = 10.5
LONG_LINE_OVERLAP_FRAC = 0.25
LONG_LINE_DEDUP_CENTER_FRAC = 0.45

# Route 2.5 extreme-shear deshear TTA parameters
DESHEAR_TRIGGER_MEAN_PROB = 0.78
DESHEAR_AMBIG_MEAN_PROB = 0.90
DESHEAR_MIN_ASPECT = 1.8
DESHEAR_MIN_RAW_H = 14.0
DESHEAR_MIN_CHARS = 3
DESHEAR_SHEARS: Tuple[float, ...] = (-0.70, -0.40, 0.40, 0.70)
DESHEAR_MIN_GAIN = 0.08
DESHEAR_MIN_MEAN_PROB = 0.65
DESHEAR_STAGE4A_MIN_WUWA = 0.55
DESHEAR_STAGE4A_MIN_MEAN_PROB = 0.72

# Cached ONNX registries keyed by absolute models_dir path
_REGISTRY_CACHE: Dict[str, "Route2ModelRegistry"] = {}


# ----------------------------------------------------------------------------
# ONNX Model Registry (Lazy Session Caching + Manifest Loading)
# ----------------------------------------------------------------------------
class Route2ModelRegistry:
    """Lazily loads and caches `font_cls.onnx` and `rec_<font>.onnx` CPU sessions."""

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir).resolve()
        self.manifest_path = self.models_dir / "models_manifest.json"
        self.manifest: Dict[str, Any] = {}
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        self._sessions: Dict[str, ort.InferenceSession] = {}
        self._vocabs: Dict[str, tv.FontVocab] = {}
        self._fallback_vocabs: Optional[Dict[str, tv.FontVocab]] = None

        prep = self.manifest.get("preprocessing", {})
        r_cfg = prep.get("router", {})
        rec_cfg = prep.get("recognizer", {})
        self.router_h = int(r_cfg.get("height", tv.DEFAULT_ROUTER_HEIGHT))
        self.router_w = int(r_cfg.get("width", tv.DEFAULT_ROUTER_WIDTH))
        self.router_min_h_wide = int(r_cfg.get("min_height_for_wide", 32))

        self.rec_h = int(rec_cfg.get("height", tv.DEFAULT_REC_HEIGHT))
        self.rec_min_w = int(rec_cfg.get("min_width", REC_MIN_W))
        self.rec_max_w = int(rec_cfg.get("max_width", REC_MAX_W))
        self.rec_align = int(rec_cfg.get("width_align", REC_ALIGN))
        self.rec_stride = int(rec_cfg.get("stride", REC_STRIDE))

        router_meta = self.manifest.get("router", {})
        self.router_classes: Tuple[str, ...] = tuple(
            router_meta.get("classes", tv.ROUTER_CLASSES)
        )
        self.router_temp = float(router_meta.get("temperature", 1.0))

    def _create_session(self, onnx_path: Path) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _resolve_model_file(self, rel_or_name: Optional[str]) -> Optional[Path]:
        if not rel_or_name:
            return None
        p = self.models_dir / rel_or_name
        return p if p.exists() else None

    def has_router(self) -> bool:
        router_meta = self.manifest.get("router", {})
        p = self._resolve_model_file(router_meta.get("file", "font_cls.onnx"))
        if p is None:
            p = self._resolve_model_file(router_meta.get("fp32_file"))
        return p is not None

    def get_router_session(self) -> Optional[ort.InferenceSession]:
        key = "__router__"
        if key in self._sessions:
            return self._sessions[key]
        router_meta = self.manifest.get("router", {})
        p = self._resolve_model_file(router_meta.get("file", "font_cls.onnx"))
        if p is None:
            p = self._resolve_model_file(router_meta.get("fp32_file"))
        if p is None:
            return None
        sess = self._create_session(p)
        self._sessions[key] = sess
        return sess

    def has_recognizer(self, font_id: str) -> bool:
        rec_meta = self.manifest.get("recognizers", {}).get(font_id, {})
        fname = rec_meta.get("file", f"rec_{font_id}.onnx")
        p = self._resolve_model_file(fname)
        if p is None:
            p = self._resolve_model_file(rec_meta.get("fp32_file"))
        return p is not None

    def get_recognizer_session(self, font_id: str) -> Optional[ort.InferenceSession]:
        key = f"rec:{font_id}"
        if key in self._sessions:
            return self._sessions[key]
        rec_meta = self.manifest.get("recognizers", {}).get(font_id, {})
        fname = rec_meta.get("file", f"rec_{font_id}.onnx")
        p = self._resolve_model_file(fname)
        if p is None:
            p = self._resolve_model_file(rec_meta.get("fp32_file"))
        if p is None:
            return None
        sess = self._create_session(p)
        self._sessions[key] = sess
        return sess

    def get_rec_temperature(self, font_id: str) -> float:
        rec_meta = self.manifest.get("recognizers", {}).get(font_id, {})
        return float(rec_meta.get("temperature", 1.0))

    def get_rec_stride(self, font_id: str) -> int:
        rec_meta = self.manifest.get("recognizers", {}).get(font_id, {})
        return int(rec_meta.get("stride", self.rec_stride))

    def get_vocab(self, font_id: str) -> tv.FontVocab:
        if font_id in self._vocabs:
            return self._vocabs[font_id]
        rec_meta = self.manifest.get("recognizers", {}).get(font_id, {})
        if "vocab" in rec_meta:
            v = tv.FontVocab.from_manifest_dict(rec_meta["vocab"])
            self._vocabs[font_id] = v
            return v
        if self._fallback_vocabs is None:
            self._fallback_vocabs = tv.load_font_vocabs()
        v = self._fallback_vocabs[font_id]
        self._vocabs[font_id] = v
        return v


def get_model_registry(models_dir: str | Path = DEFAULT_MODELS_DIR) -> Route2ModelRegistry:
    key = str(Path(models_dir).resolve())
    reg = _REGISTRY_CACHE.get(key)
    if reg is None:
        reg = Route2ModelRegistry(key)
        _REGISTRY_CACHE[key] = reg
    return reg


# ----------------------------------------------------------------------------
# Stage 4a: Neural Font Routing + Document-Level Soft Font Voting
# ----------------------------------------------------------------------------
def run_font_router_batch(
    registry: Route2ModelRegistry,
    crops_pil: Sequence[Image.Image],
) -> Optional[List[Dict[str, float]]]:
    """
    Run `font_cls.onnx` in a single batch on rectified RGB strips.
    For ultra-wide strips (`w / h > 6.5`, e.g. 20-35 char Ragunna/Federation lines),
    augments the full-strip view with 3 aspect-preserving native-height crops
    (left/center/right) in the SAME ONNX batch and blends `0.35 * full + 0.65 * mean(crops)`
    so horizontal squashing never distorts glyph geometry.
    Returns list of 9-way calibrated probability dicts `{class_name: prob}`,
    or None if router model is unavailable.
    """
    sess = registry.get_router_session()
    if sess is None or not crops_pil:
        return None

    tensors: List[np.ndarray] = []
    # Map each input strip -> (full_idx, [crop_idxs])
    index_map: List[Tuple[int, List[int]]] = []
    win_aspect = float(registry.router_w) / float(max(1, registry.router_h))

    for im in crops_pil:
        full_idx = len(tensors)
        tensors.append(
            tv.preprocess_router_image(
                im,
                target_h=registry.router_h,
                target_w=registry.router_w,
                min_h_for_wide=registry.router_min_h_wide,
            )
        )
        crop_idxs: List[int] = []
        w, h = im.size
        if h > 0 and (float(w) / float(h)) > WIDE_ROUTER_ASPECT:
            crop_w = max(8, int(round(float(h) * win_aspect)))
            if w > int(crop_w * 1.15):
                xs = [0, max(0, (w - crop_w) // 2), max(0, w - crop_w)]
                for x0 in xs:
                    sub = im.crop((x0, 0, min(w, x0 + crop_w), h))
                    crop_idxs.append(len(tensors))
                    tensors.append(
                        tv.preprocess_router_image(
                            sub,
                            target_h=registry.router_h,
                            target_w=registry.router_w,
                            min_h_for_wide=registry.router_min_h_wide,
                        )
                    )
        index_map.append((full_idx, crop_idxs))

    batch = np.stack(tensors, axis=0).astype(np.float32)  # [N_views, 3, 48, 256]
    in_name = sess.get_inputs()[0].name
    logits = sess.run(None, {in_name: batch})[0]  # [N_views, 9]
    probs = tv.softmax_with_temperature(logits, temperature=registry.router_temp)

    classes = registry.router_classes
    out: List[Dict[str, float]] = []
    for full_idx, crop_idxs in index_map:
        if crop_idxs:
            crop_mean = np.mean(probs[crop_idxs], axis=0)
            row = 0.20 * probs[full_idx] + 0.80 * crop_mean
        else:
            row = probs[full_idx]
        d = {cls_name: float(row[i]) for i, cls_name in enumerate(classes)}
        out.append(d)
    return out


def apply_neural_doc_font_voting(
    routed_items: List[Dict[str, Any]],
) -> None:
    """
    Document-level soft font voting across >=2 surviving candidate WuWa strips:
    Aggregates 7-font distributions weighted by `wuwa_prob * strip_width` and
    gently blends (0.70 local + 0.30 doc) ONLY for strips where raw top-1 font
    probability < 0.90 (never overriding high-confidence strips!).
    """
    if len(routed_items) < 2:
        return

    weighted = {fid: 0.0 for fid in ls.WUWA_FONT_IDS}
    total_w = 0.0
    for it in routed_items:
        wp = float(it["wuwa_prob"])
        sw = float(it["crop_pil"].width)
        w = max(1e-3, wp * sw)
        fp = it["router_probs"]
        sum7 = sum(float(fp.get(fid, 0.0)) for fid in ls.WUWA_FONT_IDS) or 1.0
        for fid in ls.WUWA_FONT_IDS:
            weighted[fid] += w * (float(fp.get(fid, 0.0)) / sum7)
        total_w += w

    if total_w <= 1e-6:
        return

    doc_dist = {fid: weighted[fid] / total_w for fid in ls.WUWA_FONT_IDS}
    ranked_doc = sorted(doc_dist.items(), key=lambda kv: -kv[1])
    if ranked_doc[0][1] < 0.45 or (ranked_doc[0][1] - ranked_doc[1][1]) < 0.15:
        return

    doc_top_font = ranked_doc[0][0]
    for it in routed_items:
        fp = it["router_probs"]
        ranked7 = sorted(
            ((fid, float(fp.get(fid, 0.0))) for fid in ls.WUWA_FONT_IDS),
            key=lambda kv: -kv[1],
        )
        raw_p1 = ranked7[0][1]
        if raw_p1 >= 0.90:
            # Never override high-confidence lines
            continue
        wp = float(it["wuwa_prob"])
        sum7 = sum(v for _, v in ranked7) or 1.0
        blended_fp = dict(fp)
        for fid in ls.WUWA_FONT_IDS:
            norm_local = float(fp.get(fid, 0.0)) / sum7
            blended_7 = 0.70 * norm_local + 0.30 * doc_dist[fid]
            blended_fp[fid] = wp * blended_7
        it["voted_probs"] = blended_fp
        it["doc_vote_font"] = doc_top_font


# ----------------------------------------------------------------------------
# Stage 4b: ONNX Specialist CTC Inference (+ 180-deg Rescue + Lattice Builder)
# ----------------------------------------------------------------------------
def _run_rec_onnx_once(
    registry: Route2ModelRegistry,
    font_id: str,
    crop_pil: Image.Image,
    strip_edge_spaces: bool = True,
) -> Optional[Dict[str, Any]]:
    sess = registry.get_recognizer_session(font_id)
    if sess is None:
        return None
    vocab = registry.get_vocab(font_id)
    stride = registry.get_rec_stride(font_id)
    temp = registry.get_rec_temperature(font_id)

    tensor_chw, valid_w = tv.preprocess_rec_image(
        crop_pil,
        target_h=registry.rec_h,
        min_w=registry.rec_min_w,
        max_w=registry.rec_max_w,
        align=registry.rec_align,
    )
    batch = tensor_chw[np.newaxis, ...].astype(np.float32)  # [1, 3, 48, W_pad]
    in_name = sess.get_inputs()[0].name
    logits = sess.run(None, {in_name: batch})[0]  # [1, T, V]
    valid_frames = max(1, int(math.ceil(float(valid_w) / float(max(1, stride)))))

    # Request top_k=4 so filtering SPACE_TOKEN from non-space char top3 still leaves 3 chars
    ctc = tv.decode_ctc_greedy(
        logits[0],
        vocab=vocab,
        temperature=temp,
        top_k=4,
        stride=stride,
        valid_frames=valid_frames,
        strip_edge_spaces=strip_edge_spaces,
    )
    return {
        "ctc": ctc,
        "valid_w": valid_w,
        "vocab": vocab,
        "temperature": temp,
        "stride": stride,
        "crop_pil": crop_pil,
    }


def _estimate_char_width_px(char_recs: Sequence[Dict[str, Any]], strip_h: float) -> float:
    """Estimate typical character pitch in full-strip pixels from non-space centers."""
    xs = [c["gcx"] for c in char_recs if c["char"] != tv.SPACE_TOKEN]
    diffs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1) if (xs[i + 1] - xs[i]) > 1.0]
    if diffs:
        med = float(np.median(diffs))
        return float(np.clip(med, 0.35 * strip_h, 1.35 * strip_h))
    return 0.65 * max(1.0, float(strip_h))


def _stitch_two_window_chars(
    prev_chars: List[Dict[str, Any]],
    curr_chars: List[Dict[str, Any]],
    ov_x0: float,
    ov_x1: float,
    strip_h: float,
) -> List[Dict[str, Any]]:
    """
    Stitch decoded character lists from two adjacent overlapping horizontal windows
    sharing `[ov_x0, ov_x1]` in full-strip coordinates.
    """
    if not prev_chars:
        return list(curr_chars)
    if not curr_chars:
        return list(prev_chars)

    ov_mid = 0.5 * (ov_x0 + ov_x1)
    ov_span = max(1.0, ov_x1 - ov_x0)
    char_w = _estimate_char_width_px(prev_chars + curr_chars, strip_h)
    anchor_tol = max(0.85 * strip_h, 1.60 * char_w)
    dedup_tol = LONG_LINE_DEDUP_CENTER_FRAC * char_w

    prev_before = [c for c in prev_chars if c["gcx"] < ov_x0]
    prev_ov = [c for c in prev_chars if c["gcx"] >= ov_x0]
    curr_ov = [c for c in curr_chars if c["gcx"] <= ov_x1]
    curr_after = [c for c in curr_chars if c["gcx"] > ov_x1]

    # 1) Try character + x-position anchor alignment inside the overlap zone
    best_seam: Optional[Tuple[Tuple[int, int, float, float], int, int]] = None
    if prev_ov and curr_ov:
        for i, pc in enumerate(prev_ov):
            for j, cc in enumerate(curr_ov):
                if pc["char"] != cc["char"]:
                    continue
                if abs(pc["gcx"] - cc["gcx"]) > anchor_tol:
                    continue
                # Expand contiguous matching run forward and backward around (i, j)
                b_steps = 0
                while (
                    i - b_steps - 1 >= 0
                    and j - b_steps - 1 >= 0
                    and prev_ov[i - b_steps - 1]["char"] == curr_ov[j - b_steps - 1]["char"]
                    and abs(prev_ov[i - b_steps - 1]["gcx"] - curr_ov[j - b_steps - 1]["gcx"]) <= anchor_tol
                ):
                    b_steps += 1
                f_steps = 0
                while (
                    i + f_steps + 1 < len(prev_ov)
                    and j + f_steps + 1 < len(curr_ov)
                    and prev_ov[i + f_steps + 1]["char"] == curr_ov[j + f_steps + 1]["char"]
                    and abs(prev_ov[i + f_steps + 1]["gcx"] - curr_ov[j + f_steps + 1]["gcx"]) <= anchor_tol
                ):
                    f_steps += 1
                run_len = b_steps + 1 + f_steps
                if run_len == 1 and pc["char"] == tv.SPACE_TOKEN:
                    continue
                mid_x = 0.5 * (pc["gcx"] + cc["gcx"])
                dist_pen = -abs(mid_x - ov_mid) / ov_span
                key = (
                    run_len,
                    1 if pc["char"] != tv.SPACE_TOKEN else 0,
                    round(dist_pen, 4),
                    round(min(pc["prob"], cc["prob"]), 4),
                )
                if best_seam is None or key > best_seam[0]:
                    best_seam = (key, i, j)

    if best_seam is not None:
        _, i_a, j_a = best_seam
        pc = prev_ov[i_a]
        cc = curr_ov[j_a]
        # Prefer the copy farther from its artificial crop boundary (tiebreak by prob)
        if abs(pc["edge_margin"] - cc["edge_margin"]) <= 0.20 * strip_h:
            seam_char = pc if pc["prob"] >= cc["prob"] else cc
        else:
            seam_char = pc if pc["edge_margin"] >= cc["edge_margin"] else cc
        stitched = prev_before + prev_ov[:i_a] + [seam_char] + curr_ov[j_a + 1 :] + curr_after
    else:
        # 2) Fallback: split at overlap midpoint & deduplicate boundary straddlers
        p_keep = [c for c in prev_ov if c["gcx"] <= ov_mid]
        c_keep = [c for c in curr_ov if c["gcx"] > ov_mid]
        while p_keep and c_keep:
            # Find last non-space in p_keep and first non-space in c_keep
            pi = len(p_keep) - 1
            while pi >= 0 and p_keep[pi]["char"] == tv.SPACE_TOKEN:
                pi -= 1
            ci = 0
            while ci < len(c_keep) and c_keep[ci]["char"] == tv.SPACE_TOKEN:
                ci += 1
            if pi < 0 or ci >= len(c_keep):
                break
            pc = p_keep[pi]
            cc = c_keep[ci]
            if abs(cc["gcx"] - pc["gcx"]) <= dedup_tol:
                if (pc["edge_margin"], pc["prob"]) >= (cc["edge_margin"], cc["prob"]):
                    c_keep.pop(ci)
                else:
                    p_keep.pop(pi)
            else:
                break
        stitched = prev_before + p_keep + c_keep + curr_after

    # 3) Safety deduplication for any adjacent non-space chars closer than 0.45 * char_width
    cleaned: List[Dict[str, Any]] = []
    for c in stitched:
        if (
            c["char"] != tv.SPACE_TOKEN
            and cleaned
            and cleaned[-1]["char"] != tv.SPACE_TOKEN
            and abs(c["gcx"] - cleaned[-1]["gcx"]) <= dedup_tol
        ):
            prev_c = cleaned[-1]
            if (c["edge_margin"], c["prob"]) > (prev_c["edge_margin"], prev_c["prob"]):
                cleaned[-1] = c
            continue
        cleaned.append(c)
    return cleaned


def run_rec_onnx_long_line(
    registry: Route2ModelRegistry,
    font_id: str,
    crop_pil: Image.Image,
) -> Optional[Dict[str, Any]]:
    """
    Sliding-window ONNX CTC recognizer for ultra-wide strips (`w / h > 14.0`).

    Slices `crop_pil` into overlapping horizontal windows of width `round(10.5 * sh)`
    with 25% overlap (`stride = round(0.75 * win_w)`), keeping every window inside
    the recognizer's native training width (`~504px < 640px`), maps `x_span_px` into
    full-strip coordinates, and stitches adjacent windows cleanly across overlap seams.
    """
    sess = registry.get_recognizer_session(font_id)
    if sess is None:
        return None
    sw, sh = crop_pil.size
    if sw <= 0 or sh <= 0:
        return None
    if (float(sw) / float(sh)) <= LONG_LINE_SLIDING_AR:
        return _run_rec_onnx_once(registry, font_id, crop_pil)

    vocab = registry.get_vocab(font_id)
    stride = registry.get_rec_stride(font_id)
    temp = registry.get_rec_temperature(font_id)

    win_w = max(16, int(round(LONG_LINE_WIN_ASPECT * float(sh))))
    stride_w = max(8, int(round((1.0 - LONG_LINE_OVERLAP_FRAC) * float(win_w))))

    starts: List[int] = []
    x = 0
    while x < sw:
        if x + win_w >= sw:
            x_last = max(0, sw - win_w)
            if not starts or x_last > starts[-1]:
                starts.append(x_last)
            break
        starts.append(x)
        x += stride_w

    if len(starts) <= 1:
        return _run_rec_onnx_once(registry, font_id, crop_pil)

    win_results: List[Tuple[int, int, List[Dict[str, Any]], int]] = []
    total_frames = 0
    n_wins = len(starts)

    for wi, wx0 in enumerate(starts):
        wx1 = min(sw, wx0 + win_w)
        sub_w = wx1 - wx0
        if sub_w <= 2:
            continue
        sub_pil = crop_pil.crop((wx0, 0, wx1, sh))
        rec_k = _run_rec_onnx_once(registry, font_id, sub_pil, strip_edge_spaces=False)
        if rec_k is None:
            continue
        ctc_k: tv.CTCDecodeResult = rec_k["ctc"]
        valid_w_k = max(1, int(rec_k["valid_w"]))
        x_scale_k = float(sub_w) / float(valid_w_k)
        total_frames += int(ctc_k.num_frames)

        recs_k: List[Dict[str, Any]] = []
        for dc in ctc_k.chars:
            gx0 = max(0.0, min(float(sw - 1), float(wx0) + float(dc.x_span_px[0]) * x_scale_k))
            gx1 = max(gx0 + 1.0, min(float(sw), float(wx0) + float(dc.x_span_px[1]) * x_scale_k))
            gcx = 0.5 * (gx0 + gx1)
            dist_left = gcx - float(wx0)
            dist_right = float(wx1) - gcx
            if wi == 0:
                edge_margin = dist_right
            elif wi == n_wins - 1:
                edge_margin = dist_left
            else:
                edge_margin = min(dist_left, dist_right)
            recs_k.append({
                "dc": dc,
                "char": dc.char,
                "prob": float(dc.prob),
                "gx0": gx0,
                "gx1": gx1,
                "gcx": gcx,
                "edge_margin": float(edge_margin),
            })
        win_results.append((wx0, wx1, recs_k, int(ctc_k.num_frames)))

    if not win_results:
        return None

    merged_recs = list(win_results[0][2])
    prev_wx1 = float(win_results[0][1])
    for wx0, wx1, recs_k, _nf in win_results[1:]:
        ov_x0 = float(wx0)
        ov_x1 = max(ov_x0 + 1.0, prev_wx1)
        merged_recs = _stitch_two_window_chars(merged_recs, recs_k, ov_x0, ov_x1, float(sh))
        prev_wx1 = float(wx1)

    raw_text = "".join(c["char"] for c in merged_recs)

    # Strip edge spaces and collapse consecutive spaces (matching tv.decode_ctc_greedy)
    start_i = 0
    end_i = len(merged_recs)
    while start_i < end_i and merged_recs[start_i]["char"] == tv.SPACE_TOKEN:
        start_i += 1
    while end_i > start_i and merged_recs[end_i - 1]["char"] == tv.SPACE_TOKEN:
        end_i -= 1
    merged_recs = merged_recs[start_i:end_i]

    collapsed: List[Dict[str, Any]] = []
    for c in merged_recs:
        if c["char"] == tv.SPACE_TOKEN and collapsed and collapsed[-1]["char"] == tv.SPACE_TOKEN:
            continue
        collapsed.append(c)

    decoded_chars: List[tv.DecodedChar] = []
    for c in collapsed:
        dc = c["dc"]
        px0 = max(0, min(sw - 1, int(round(c["gx0"]))))
        px1 = max(px0 + 1, min(sw, int(round(c["gx1"]))))
        decoded_chars.append(
            tv.DecodedChar(
                char=dc.char,
                token_id=dc.token_id,
                prob=dc.prob,
                mean_prob=dc.mean_prob,
                blank_prob=dc.blank_prob,
                frame_start=int(round(px0 / float(max(1, stride)))),
                frame_end=max(1, int(round(px1 / float(max(1, stride))))),
                peak_frame=int(round(0.5 * (px0 + px1) / float(max(1, stride)))),
                x_span=(float(px0) / float(sw), float(px1) / float(sw)),
                x_span_px=(px0, px1),
                topk=list(dc.topk),
            )
        )

    text = "".join(c.char for c in decoded_chars)
    non_space_probs = [c.prob for c in decoded_chars if c.char != tv.SPACE_TOKEN]
    if non_space_probs:
        log_sum = sum(math.log(max(p, 1e-7)) for p in non_space_probs)
        geo_conf = math.exp(log_sum / len(non_space_probs))
        mean_conf = float(np.mean(non_space_probs))
        min_conf = float(np.min(non_space_probs))
    else:
        geo_conf = 0.0
        mean_conf = 0.0
        min_conf = 0.0

    ctc_stitched = tv.CTCDecodeResult(
        text=text,
        raw_text=raw_text,
        chars=decoded_chars,
        confidence=geo_conf,
        mean_char_prob=mean_conf,
        min_char_prob=min_conf,
        num_frames=max(1, total_frames),
        temperature=float(temp),
    )
    return {
        "ctc": ctc_stitched,
        "valid_w": sw,  # x_span_px is already in full-strip pixel coords
        "vocab": vocab,
        "temperature": temp,
        "stride": stride,
        "crop_pil": crop_pil,
        "stitched_windows": len(win_results),
    }


def _run_rec_onnx_auto_width(
    registry: Route2ModelRegistry,
    font_id: str,
    crop_pil: Image.Image,
) -> Optional[Dict[str, Any]]:
    """
    Dispatch single-pass vs sliding-window CTC based on strip aspect ratio:
      - ar <= 14.0: standard single-pass ONNX CTC
      - 14.0 < ar <= 18.0: compare stitched vs single-pass (max_w=640), keep higher mean_char_prob
      - ar > 18.0: always prefer stitched (fallback to single-pass only if empty)
    """
    sw, sh = crop_pil.size
    ar = float(sw) / float(max(1, sh))
    if ar <= LONG_LINE_SLIDING_AR:
        return _run_rec_onnx_once(registry, font_id, crop_pil)

    stitched = run_rec_onnx_long_line(registry, font_id, crop_pil)
    stitched_has_chars = (
        stitched is not None
        and any(c.char != tv.SPACE_TOKEN for c in stitched["ctc"].chars)
    )
    if ar > LONG_LINE_ALWAYS_STITCH_AR:
        if stitched_has_chars:
            return stitched
        return _run_rec_onnx_once(registry, font_id, crop_pil)

    single = _run_rec_onnx_once(registry, font_id, crop_pil)
    single_has_chars = (
        single is not None
        and any(c.char != tv.SPACE_TOKEN for c in single["ctc"].chars)
    )
    if stitched_has_chars and single_has_chars:
        if float(stitched["ctc"].mean_char_prob) >= float(single["ctc"].mean_char_prob):
            return stitched
        return single
    return stitched if stitched_has_chars else single


def run_rec_onnx_with_rot180(
    registry: Route2ModelRegistry,
    font_id: str,
    crop_pil: Image.Image,
    allow_rot180: bool = True,
) -> Optional[Dict[str, Any]]:
    """Run specialist ONNX recognizer upright (with long-line stitching if wide), and test 180-deg flip if mean_char_prob < 0.65."""
    up = _run_rec_onnx_auto_width(registry, font_id, crop_pil)
    if up is None:
        return None
    up["rotated_180"] = False
    up_mean = float(up["ctc"].mean_char_prob)

    if allow_rot180 and up_mean < ROT180_TRIGGER_MEAN:
        rot_pil = crop_pil.transpose(Image.ROTATE_180)
        rot = _run_rec_onnx_auto_width(registry, font_id, rot_pil)
        if rot is not None:
            rot_mean = float(rot["ctc"].mean_char_prob)
            if rot_mean >= up_mean + ROT180_MIN_GAIN and rot_mean >= ROT180_MIN_SCORE:
                rot["rotated_180"] = True
                return rot
    return up


def _apply_shear_factor(crop_pil: Image.Image, shear: float) -> Image.Image:
    """Apply horizontal affine deshear with BORDER_REPLICATE horizontal padding so edges never clip."""
    arr = np.asarray(crop_pil.convert("RGB"), dtype=np.uint8)
    H, W = arr.shape[:2]
    if H <= 1 or W <= 1:
        return crop_pil.copy()
    pad = int(math.ceil(abs(float(shear)) * float(H) * 0.55))
    out_w = W + 2 * pad
    M = np.array(
        [[1.0, float(shear), float(pad) - float(shear) * (float(H) * 0.5)], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        arr,
        M,
        (out_w, H),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(warped)


def _is_repetitive_ctc_collapse(text: str) -> bool:
    """Detect degenerate CTC repetition collapse (e.g. 'Μ1 ΜΨ ΜΜΜΜ1ΜΨ.') on over-sheared strips."""
    ns = "".join(ch for ch in (text or "") if not ch.isspace())
    if len(ns) < 5:
        return False
    # Any run of >= 4 identical consecutive characters
    run = 1
    for i in range(1, len(ns)):
        if ns[i] == ns[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    counts: Dict[str, int] = {}
    for ch in ns:
        counts[ch] = counts.get(ch, 0) + 1
    max_freq = max(counts.values())
    ratio = float(max_freq) / float(len(ns))
    if ratio >= 0.60 or (len(ns) >= 6 and ratio >= 0.50):
        return True
    if len(ns) >= 6 and len(counts) <= 2:
        return True
    return False


def _try_deshear_rescue(
    registry: Route2ModelRegistry,
    item: Dict[str, Any],
    orig_line: Optional[Dict[str, Any]],
    orig_mean_prob: float,
    font_names: Dict[str, str],
    forced_font: Optional[str],
    img_w: int,
    img_h: int,
    is_stage4a_rescue: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Route 2.5 extreme-shear deshear TTA rescue for heavily tilted/sheared strips
    (e.g. 2D PV tilted pages where letter stems lean -35 deg to -50 deg after
    baseline rectification).

    Tests `shear in (-0.70, -0.40, +0.40, +0.70)` with BORDER_REPLICATE horizontal
    padding, re-runs font router (if auto) + specialist CTC, and accepts ONLY if
    `mean_char_prob` improves by `>= +0.08` AND achieves `mean_char_prob >= 0.65`
    (with stricter OOD/wuwa_prob guard when rescuing a Stage 4a router-rejected strip).
    """
    crop_pil: Image.Image = item["crop_pil"]
    sw, sh = crop_pil.size
    raw_h = float(item.get("raw_h", sh))
    if sh <= 0 or (float(sw) / float(sh)) < DESHEAR_MIN_ASPECT or raw_h < DESHEAR_MIN_RAW_H:
        return None

    sheared_pils = [_apply_shear_factor(crop_pil, s) for s in DESHEAR_SHEARS]
    router_available = registry.has_router()
    routed_shears: Optional[List[Dict[str, float]]] = None
    if forced_font is None and router_available:
        routed_shears = run_font_router_batch(registry, sheared_pils)

    orig_text = orig_line.get("text", "") if orig_line is not None else ""
    orig_is_rep = _is_repetitive_ctc_collapse(orig_text)
    orig_font = orig_line.get("font") if orig_line is not None else None
    doc_vote_font = item.get("doc_vote_font")

    is_orig_clutter = (forced_font is None) and (orig_line is None or float(orig_mean_prob) < CLUTTER_MIN_MEAN_PROB_AUTO)
    min_req_mean = max(
        DESHEAR_MIN_MEAN_PROB,
        float(orig_mean_prob) + DESHEAR_MIN_GAIN,
    )
    if is_stage4a_rescue or is_orig_clutter:
        min_req_mean = max(min_req_mean, DESHEAR_STAGE4A_MIN_MEAN_PROB)

    best_cand: Optional[Tuple[float, Dict[str, Any]]] = None

    for idx_s, (shear, sh_pil) in enumerate(zip(DESHEAR_SHEARS, sheared_pils)):
        if forced_font is not None:
            sh_probs = {fid: (1.0 if fid == forced_font else 0.0) for fid in ls.WUWA_FONT_IDS}
            sh_probs["normal_ui"] = 0.0
            sh_probs["pseudo_ood"] = 0.0
            sh_wp = 1.0
            cand_fonts = [(forced_font, 1.0)]
        elif routed_shears is not None:
            sh_probs = routed_shears[idx_s]
            p_ui = float(sh_probs.get("normal_ui", 0.0))
            p_ood = float(sh_probs.get("pseudo_ood", 0.0))
            sh_wp = max(0.0, min(1.0, 1.0 - p_ui - p_ood))
            if p_ui >= ROUTER_UI_DROP_THRESH or p_ood >= ROUTER_OOD_DROP_THRESH or sh_wp < ROUTER_MIN_WUWA_PROB:
                continue
            if is_stage4a_rescue and (sh_wp < DESHEAR_STAGE4A_MIN_WUWA or p_ood >= 0.45):
                continue
            if is_orig_clutter and (not is_stage4a_rescue) and sh_wp < LINE_OK_WUWA_PROB:
                continue
            ranked7 = sorted(
                ((fid, float(sh_probs.get(fid, 0.0))) for fid in ls.WUWA_FONT_IDS),
                key=lambda kv: -kv[1],
            )
            cand_fonts = [ranked7[0]]
            # Also evaluate original / document-voted font when plausible to prevent wrong-font shear flips
            seen_f = {ranked7[0][0]}
            for extra_f, min_p in ((orig_font, 0.15), (doc_vote_font, 0.12)):
                if extra_f and extra_f not in seen_f and float(sh_probs.get(extra_f, 0.0)) >= min_p:
                    cand_fonts.append((extra_f, float(sh_probs[extra_f])))
                    seen_f.add(extra_f)
            if is_orig_clutter and doc_vote_font:
                # Never resurrect a sub-clutter strip into a foreign font conflicting with doc_vote_font
                cand_fonts = [(f, p) for (f, p) in cand_fonts if f == doc_vote_font]
                if not cand_fonts:
                    continue
        else:
            continue

        deshear_deg = math.degrees(math.atan(float(shear)))
        for fid, fprob in cand_fonts:
            if not registry.has_recognizer(fid):
                continue
            rec_out = run_rec_onnx_with_rot180(registry, fid, sh_pil, allow_rot180=True)
            if rec_out is None:
                continue
            ctc = rec_out["ctc"]
            non_space = [c for c in ctc.chars if c.char != tv.SPACE_TOKEN]
            if len(non_space) < DESHEAR_MIN_CHARS:
                continue
            mp = float(ctc.mean_char_prob)
            if mp < min_req_mean:
                continue
            if (not orig_is_rep) and _is_repetitive_ctc_collapse(ctc.text):
                continue

            rec_line = _build_neural_line_record(
                item=item,
                font_id=fid,
                font_name=font_names.get(fid, fid),
                rec_out=rec_out,
                font_probs_9=sh_probs,
                wuwa_prob=sh_wp,
                forced_font=forced_font,
                dual_run_used=False,
                img_w=img_w,
                img_h=img_h,
                deshear_deg=deshear_deg,
            )
            if rec_line is None:
                continue
            score = 0.35 * float(fprob) + 0.65 * mp
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, rec_line)

    return best_cand[1] if best_cand is not None else None


def _char_status_from_probs(prob: float, top2_prob: float) -> Tuple[str, float]:
    margin = max(0.0, float(prob) - float(top2_prob))
    if prob >= CHAR_OK_PROB and margin >= CHAR_OK_MARGIN:
        return "OK", margin
    if prob >= CHAR_CHECK_PROB:
        return "CHECK", margin
    return "FAIL", margin


def _build_neural_line_record(
    item: Dict[str, Any],
    font_id: str,
    font_name: str,
    rec_out: Dict[str, Any],
    font_probs_9: Dict[str, float],
    wuwa_prob: float,
    forced_font: Optional[str],
    dual_run_used: bool,
    img_w: int,
    img_h: int,
    deshear_deg: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Convert ONNX CTC output into unified Route 2 line record (compatible with Route 1 & lattice_schema)."""
    ctc: tv.CTCDecodeResult = rec_out["ctc"]
    strip_pil: Image.Image = rec_out["crop_pil"]
    sw, sh = strip_pil.size
    valid_w = max(1, int(rec_out["valid_w"]))
    x_scale = float(sw) / float(valid_w)
    rot180 = bool(rec_out.get("rotated_180", False))

    non_space_chars = [c for c in ctc.chars if c.char != tv.SPACE_TOKEN]
    if not non_space_chars:
        return None

    cy0 = max(0, int(round(0.08 * sh)))
    cy1 = max(cy0 + 1, min(sh - 1, int(round(0.92 * sh))))

    chars_json: List[Dict[str, Any]] = []
    cells_json: List[Dict[str, Any]] = []
    worst_char_status = "OK"

    for idx, dc in enumerate(non_space_chars, start=1):
        rx0, rx1 = dc.x_span_px
        x0 = max(0, min(sw - 1, int(round(rx0 * x_scale))))
        x1 = max(x0, min(sw - 1, int(round(rx1 * x_scale)) - 1))
        # Ensure readable visual box width for 1-frame CTC peaks
        min_vis_w = max(4, int(round(0.18 * sh)))
        if (x1 - x0 + 1) < min_vis_w:
            mid = (x0 + x1) // 2
            half = min_vis_w // 2
            x0 = max(0, mid - half)
            x1 = min(sw - 1, x0 + min_vis_w - 1)
        bbox = [x0, cy0, max(1, x1 - x0 + 1), max(1, cy1 - cy0 + 1)]

        # Filter SPACE_TOKEN from non-space character top3 alternatives
        top3_clean = [
            {"ch": ch_c, "prob": round(float(p_c), 4)}
            for ch_c, p_c in dc.topk
            if ch_c != tv.SPACE_TOKEN
        ][:3]
        if not top3_clean or top3_clean[0]["ch"] != dc.char:
            # Ensure decoded top-1 char is first
            top3_clean = [{"ch": dc.char, "prob": round(float(dc.prob), 4)}] + [
                t for t in top3_clean if t["ch"] != dc.char
            ][:2]

        prob = round(float(dc.prob), 4)
        top2_prob = float(top3_clean[1]["prob"]) if len(top3_clean) >= 2 else 0.0
        cst, margin = _char_status_from_probs(prob, top2_prob)
        if STATUS_RANK[cst] > STATUS_RANK[worst_char_status]:
            worst_char_status = cst

        chars_json.append({
            "pos": idx,
            "ch": dc.char,
            "label": dc.char,
            "prob": prob,
            "top3": top3_clean,
            "x_span": [x0, x1],
            "bbox": bbox,
            "status": cst,
        })
        cells_json.append({
            "index": idx,
            "bbox": bbox,
            "char": dc.char,
            "label": dc.char,
            "variant": None,
            "score": prob,
            "dice": prob,
            "margin": round(margin, 5),
            "status": cst,
            "split": False,
            "candidates": [
                {"label": t["ch"], "char": t["ch"], "font": font_id, "score": t["prob"]}
                for t in top3_clean
            ],
        })

    # Compute 7-font scores & margin
    ranked7 = sorted(
        ((fid, float(font_probs_9.get(fid, 0.0))) for fid in ls.WUWA_FONT_IDS),
        key=lambda kv: -kv[1],
    )
    font_scores = {fid: round(v, 4) for fid, v in ranked7}
    top1_font_prob = float(font_probs_9.get(font_id, 0.0))
    if forced_font:
        font_margin = None
        # When font is explicitly locked, calibrate wuwa_prob from neural char confidence
        wuwa_prob_eff = round(max(0.0, min(1.0, float(ctc.mean_char_prob))), 4)
        top1_font_prob = 1.0
    else:
        others = [v for fid, v in ranked7 if fid != font_id]
        font_margin = round(top1_font_prob - (max(others) if others else 0.0), 4)
        wuwa_prob_eff = round(max(0.0, min(1.0, float(wuwa_prob))), 4)

    # Line-level calibrated status guard (OOD/uncertain/ultra-short lines NEVER falsely report OK)
    notes: List[str] = []
    line_status = worst_char_status
    mean_p = float(ctc.mean_char_prob)
    if line_status == "OK":
        ok_reasons = []
        if wuwa_prob_eff < LINE_OK_WUWA_PROB:
            ok_reasons.append("wuwa_prob=%.2f<%.2f" % (wuwa_prob_eff, LINE_OK_WUWA_PROB))
        if top1_font_prob < LINE_OK_FONT_PROB:
            ok_reasons.append("font_prob=%.2f<%.2f" % (top1_font_prob, LINE_OK_FONT_PROB))
        if mean_p < LINE_OK_MEAN_PROB:
            ok_reasons.append("mean_prob=%.2f<%.2f" % (mean_p, LINE_OK_MEAN_PROB))
        if forced_font is None and len(chars_json) <= 2:
            ok_reasons.append("极短片段(%d字)需复核" % len(chars_json))
        elif len(chars_json) == 1 and (
            chars_json[0]["prob"] < SINGLE_CHAR_OK_PROB or wuwa_prob_eff < SINGLE_CHAR_OK_WUWA
        ):
            ok_reasons.append("孤立单字形需复核")
        if ok_reasons:
            line_status = "FAIL" if wuwa_prob_eff < 0.50 else "CHECK"
            notes.append("置信门控降级（%s）" % ", ".join(ok_reasons))

    if dual_run_used:
        notes.append("Top-2 双专家复核选定 %s" % font_id)
    if item.get("doc_vote_font"):
        notes.append("文档级软投票参考 %s" % item["doc_vote_font"])
    stitched_wins = int(rec_out.get("stitched_windows", 0))
    if stitched_wins > 1:
        notes.append("超宽行滑窗 CTC 拼接（%d 窗）" % stitched_wins)
    if deshear_deg is not None:
        notes.append("极斜切矫正 TTA (deshear=%+.1f°)" % float(deshear_deg))

    orig_quad = item["quad"] if not rot180 else np.array(
        [item["quad"][2], item["quad"][3], item["quad"][0], item["quad"][1]],
        dtype=np.float32,
    )
    orig_bbox = r1.quad_to_bbox(orig_quad, img_w, img_h)

    prep_tag = "onnx_ctc"
    if stitched_wins > 1:
        prep_tag += "_win%d" % stitched_wins
    if dual_run_used:
        prep_tag += "_dual"
    if deshear_deg is not None:
        prep_tag += "_deshear%+d" % int(round(float(deshear_deg)))
    if rot180:
        prep_tag += "_rot180"

    font_probs_clean = {k: round(float(v), 4) for k, v in font_probs_9.items()}

    return {
        "orig_quad": orig_quad,
        "orig_bbox": orig_bbox,
        "crop_pil": strip_pil,
        "font": font_id,
        "font_name": font_name,
        "font_scores": font_scores,
        "font_margin": font_margin,
        "font_probs": font_probs_clean,
        "wuwa_prob": wuwa_prob_eff,
        "text": ctc.text,
        "raw_text": ctc.text,
        "status": line_status,
        "notes": notes,
        "cells": cells_json,
        "chars": chars_json,
        "prep_used": prep_tag,
        "rec_backend": "onnx",
        "mean_char_prob": float(ctc.mean_char_prob),
        "ui_rec_raw": {
            "text": item.get("rec_text", ""),
            "score": round(float(item.get("rec_score", 0.0)), 4),
        },
        # Minimal eval shim so r1.write_route1_overlay works seamlessly
        "eval": {"status": line_status, "text": ctc.text},
    }


def _run_route1_fallback_for_strip(
    item: Dict[str, Any],
    target_font: Optional[str],
    font_probs_9: Optional[Dict[str, float]],
    wuwa_prob_router: Optional[float],
    forced_font: Optional[str],
    filter_ui_mode: str,
    img_w: int,
    img_h: int,
    total_candidates: int,
) -> List[Dict[str, Any]]:
    """
    Graceful partial-model fallback: decode a strip with Route 1's template matcher
    when `rec_<font>.onnx` is not yet present in `--models-dir`.
    """
    _, matcher = r1.get_wuwa_matcher()
    rec_txt = item.get("rec_text", "")
    rec_sc = float(item.get("rec_score", 0.0))
    cand = r1.decode_strip_multi_prep(
        matcher,
        item["crop_pil"],
        forced_font=target_font,
        allow_rot180=True,
        total_candidates=total_candidates,
    )
    if cand is None or not cand["lines"]:
        return []

    strip_pil = cand["crop_pil"]
    rot180 = bool(cand.get("rotated_180", False))
    sw, sh = strip_pil.size
    sub_lines = cand["lines"]
    out: List[Dict[str, Any]] = []

    for ln in sub_lines:
        keep, _reason = r1.filter_decoded_line_noise(
            matcher, ln, rec_txt, rec_sc, filter_ui_mode, forced_font
        )
        if not keep:
            continue

        if len(sub_lines) == 1:
            orig_quad = item["quad"] if not rot180 else np.array(
                [item["quad"][2], item["quad"][3], item["quad"][0], item["quad"][1]],
                dtype=np.float32,
            )
            line_crop = strip_pil
        else:
            orig_quad = r1.map_strip_box_to_orig_quad(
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

        ln["line_index"] = 0
        ln["orig_quad"] = orig_quad
        ln["orig_bbox"] = r1.quad_to_bbox(orig_quad, img_w, img_h)
        ln["crop_pil"] = line_crop
        ln["prep_used"] = cand["prep_used"]
        ln["ui_rec_raw"] = {"text": rec_txt, "score": round(rec_sc, 4)}

        ser = r1.serialize_line(ln, forced_font=forced_font)
        # Preserve router font_probs if router ran and font was not forced
        if font_probs_9 is not None and forced_font is None:
            ser["font_probs"] = {k: round(float(v), 4) for k, v in font_probs_9.items()}
            if wuwa_prob_router is not None:
                # Blend router wuwa_prob conservatively with template wuwa_prob
                ser["wuwa_prob"] = round(max(float(ser["wuwa_prob"]), float(wuwa_prob_router)), 4)

        ser["notes"].append("部分模型回退：未找到 rec_%s.onnx，已使用 Route 1 模板匹配" % (target_font or ser["font"]))
        mean_p = float(np.mean([c["prob"] for c in ser["chars"]])) if ser["chars"] else 0.0
        out.append({
            "orig_quad": orig_quad,
            "orig_bbox": ln["orig_bbox"],
            "crop_pil": line_crop,
            "font": ser["font"],
            "font_name": ser["font_name"],
            "font_scores": ser["font_scores"],
            "font_margin": ser["font_margin"],
            "font_probs": ser["font_probs"],
            "wuwa_prob": ser["wuwa_prob"],
            "text": ser["text"],
            "raw_text": ser["raw_text"],
            "status": ser["status"],
            "notes": ser["notes"],
            "cells": ser["cells"],
            "chars": ser["chars"],
            "prep_used": ser["prep_used"],
            "rec_backend": "route1_template_fallback",
            "mean_char_prob": mean_p,
            "ui_rec_raw": ser["ui_rec_raw"],
            "eval": {"status": ser["status"], "text": ser["text"]},
        })

    return out


# ----------------------------------------------------------------------------
# Visual Artifacts (Lines Montage + [actual | top1 | top2] Review Sheet)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _review_masks() -> Dict[Tuple[str, str], np.ndarray]:
    """Read the existing v8 glyph cache without initializing the DP matcher."""
    cache = ASSETS_DIR / "_cache" / "templates_v8"
    if cache.with_suffix(".json").is_file() and cache.with_suffix(".npz").is_file():
        entries = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))["entries"]
        with np.load(cache.with_suffix(".npz")) as data:
            masks = data["masks"].astype(np.float32, copy=False)
    else:
        # A fresh install may need the upstream template builder once.
        _, matcher = r1.get_wuwa_matcher()
        entries, masks = matcher.entries, matcher.masks
    lookup = {}
    for entry, mask in zip(entries, masks, strict=True):
        lookup.setdefault((entry["font"], entry["ch"]), mask)
    return lookup


def _lookup_template_png(
    matcher: Optional[wf.Matcher],
    font_id: str,
    ch: str,
    out_size: int = 120,
) -> Optional[Image.Image]:
    if matcher is None:
        mask = _review_masks().get((font_id, ch))
    else:
        mask = next((matcher.masks[i] for i in matcher.font_idx.get(font_id, ())
                     if matcher.entries[i]["ch"] == ch), None)
    if mask is None:
        return None
    pixels = 255 - (mask * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(pixels).resize((out_size, out_size), Image.BILINEAR).convert("RGB")


def _render_route2_review_tile(
    line_num: int,
    ch_item: Dict[str, Any],
    actual_crop: Image.Image,
    tmpl_imgs: List[Image.Image],
    tile_w: int = 112,
    tile_h: int = 112,
) -> Image.Image:
    pad = 8
    label_h = 44
    cols = 1 + max(1, len(tmpl_imgs))
    w = cols * tile_w + (cols + 1) * pad
    h = tile_h + label_h + pad * 2
    tile = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(tile)
    st = ch_item["status"]
    color = (20, 120, 40) if st == "OK" else ((200, 110, 0) if st == "CHECK" else (200, 30, 30))

    # Actual rectified character patch
    x = pad
    a = actual_crop.convert("RGB")
    sc = min(float(tile_w) / max(1, a.width), float(tile_h) / max(1, a.height))
    a_rs = a.resize((max(1, int(round(a.width * sc))), max(1, int(round(a.height * sc)))), Image.LANCZOS)
    tile.paste(a_rs, (x + (tile_w - a_rs.width) // 2, pad + (tile_h - a_rs.height) // 2))
    dr.rectangle([x, pad, x + tile_w, pad + tile_h], outline=(60, 60, 60), width=2)
    x += tile_w + pad

    for ti, tim in enumerate(tmpl_imgs):
        t2 = tim.resize((min(tile_w, tile_h), min(tile_w, tile_h)), Image.LANCZOS)
        tile.paste(t2, (x + (tile_w - t2.width) // 2, pad + (tile_h - t2.height) // 2))
        dr.rectangle([x, pad, x + tile_w, pad + tile_h], outline=color if ti == 0 else (150, 150, 150), width=2)
        x += tile_w + pad

    top3 = ch_item.get("top3") or []
    alt_s = (
        "2nd: %s %.2f" % (top3[1]["ch"], float(top3[1]["prob"]))
        if len(top3) >= 2 else "2nd: -"
    )
    if len(top3) >= 3:
        alt_s += "  3rd: %s %.2f" % (top3[2]["ch"], float(top3[2]["prob"]))
    line1 = "L%d#%02d -> %s  p=%.2f  [%s]" % (line_num, ch_item["pos"], ch_item["ch"], float(ch_item["prob"]), st)
    r1.draw_label(dr, (pad, tile_h + pad + 2), line1, size=14, fill=color, bg=(255, 255, 255))
    dr.text((pad, tile_h + pad + 22), alt_s, font=r1.pil_label_font(12), fill=(90, 90, 90))
    return tile


def write_route2_line_and_review_artifacts(
    kept_lines: List[Dict[str, Any]],
    out_dir: str,
    matcher: Optional[wf.Matcher] = None,
) -> Tuple[Optional[str], Optional[str]]:
    if not kept_lines:
        return None, None

    lines_dir = os.path.join(out_dir, "lines")
    os.makedirs(lines_dir, exist_ok=True)

    all_strips: List[Image.Image] = []
    review_tiles: List[Image.Image] = []

    for ln in kept_lines:
        li = ln["line_index"]
        strip = ln["crop_pil"].convert("RGB")
        cw, ch = strip.size
        scale = max(1.0, min(4.0, max(900.0 / max(1, cw), 72.0 / max(1, ch))))
        up_w = max(1, int(round(cw * scale)))
        up_h = max(1, int(round(ch * scale)))
        crop_up = strip.resize((up_w, up_h), Image.LANCZOS)

        title_h = 40
        canvas = Image.new("RGB", (max(up_w, 560), up_h + title_h), (255, 255, 255))
        canvas.paste(crop_up, (0, title_h))
        dr = ImageDraw.Draw(canvas)
        st = ln["status"]
        status_col = (20, 140, 45) if st == "OK" else ((210, 120, 0) if st == "CHECK" else (200, 30, 30))
        title = "L%d  %s (%s)  [%s]  wuwa=%.2f  %s  |  %s" % (
            li + 1, ln["font_name"], ln["font"], st, float(ln["wuwa_prob"]), ln["rec_backend"], ln["text"]
        )
        dr.text((8, 9), title, font=r1.pil_label_font(17), fill=status_col)

        for ch_item in ln["chars"]:
            bx, by, bw, bh = ch_item["bbox"]
            x0 = int(round(bx * scale))
            x1 = int(round((bx + bw) * scale))
            y0 = int(round(by * scale)) + title_h
            y1 = int(round((by + bh) * scale)) + title_h
            cst = ch_item["status"]
            color = (30, 165, 60) if cst == "OK" else ((230, 140, 20) if cst == "CHECK" else (220, 40, 40))
            dr.rectangle([x0, y0, x1, y1], outline=color, width=2)
            lbl = "%d:%s" % (ch_item["pos"], ch_item["ch"])
            dr.text((x0, max(title_h, y0 - 16)), lbl, font=r1.pil_label_font(14), fill=color)

            if cst != "OK":
                px0 = max(0, bx - 2)
                py0 = max(0, by - 2)
                px1 = min(cw, bx + bw + 2)
                py1 = min(ch, by + bh + 2)
                patch = strip.crop((px0, py0, max(px0 + 1, px1), max(py0 + 1, py1)))
                timgs: List[Image.Image] = []
                for cand in (ch_item.get("top3") or [])[:2]:
                    tim = _lookup_template_png(matcher, ln["font"], cand["ch"], out_size=120)
                    if tim is not None:
                        timgs.append(tim)
                review_tiles.append(_render_route2_review_tile(li + 1, ch_item, patch, timgs))

        canvas.save(os.path.join(lines_dir, "line_%02d.png" % (li + 1)))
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


def _filter_neural_line_noise(
    ln: Dict[str, Any],
    filter_ui_mode: str,
    forced_font: Optional[str],
    micro_ui_rescue: bool = False,
) -> Tuple[bool, str]:
    """
    Post-recognition quality, standard-UI cross-check, and clutter filter for Route 2.
    Returns (keep, reason).
    """
    chars = ln.get("chars") or []
    n = len(chars)
    if n == 0:
        return False, "ctc_empty"

    alnum = sum(1 for c in chars if bool(r1.ALNUM_OR_GREEK_RE.search(c.get("ch", ""))))
    if alnum == 0:
        return False, "punct_only_clutter"

    mp = float(ln.get("mean_char_prob", 0.0))
    wuwa = float(ln.get("wuwa_prob", 1.0))
    fp = float((ln.get("font_probs") or {}).get(ln["font"], 1.0 if forced_font else 0.0))
    bbox = ln.get("orig_bbox") or [0, 0, 0, 0]
    ui_raw = ln.get("ui_rec_raw") or {}
    ui_txt = (ui_raw.get("text") or "").strip()
    ui_sc = float(ui_raw.get("score") or 0.0)

    # 1) Standard ASCII / ALL-CAPS / HUD-digit UI cross-check (mirrors Route 1 Rule B)
    # Active whenever filter_ui_mode == "auto" — even when --font <id> is specified,
    # locking the WuWa font should NOT force-decode standard English HUD text as WuWa!
    if filter_ui_mode == "auto":
        if r1.is_high_conf_ascii_ui_candidate(ui_txt, ui_sc) and mp < UI_POST_ASCII_MAX_MEANP:
            return False, "standard_ui_post"
        ui_alnum = sum(1 for ch in ui_txt if ch.isascii() and ch.isalnum())
        if (
            ui_sc >= UI_POST_SHORT_SCORE
            and len(ui_txt) >= 1
            and ui_alnum >= 1
            and n <= 2
            and mp < UI_POST_SHORT_MAX_MEANP
        ):
            return False, "standard_ui_short"

    # 2) Neural clutter suppression
    if forced_font is None:
        if wuwa < ROUTER_MIN_WUWA_PROB:
            return False, "low_wuwa_prob"
        if mp < CLUTTER_MIN_MEAN_PROB_AUTO:
            return False, "low_mean_prob"
        # Trying three orientations can inflate confidence on HUD icons.
        # Require at least two characters and the usual short-line evidence.
        if ln.get("vertical_mode") and (n < 2 or mp < 0.78 or fp < 0.50):
            return False, "vertical_clutter"
        if micro_ui_rescue and n <= 3 and max(bbox[2:]) <= 24 and mp < 0.78:
            return False, "micro_ui_clutter"
        # A faster detector can reach more HUD icons within the tiled time budget.
        # Without neighboring glyphs, require the usual OK font confidence there.
        min_single_font = LINE_OK_FONT_PROB if micro_ui_rescue else 0.65
        if n == 1 and (mp < 0.88 or fp < min_single_font or max(bbox[2], bbox[3]) <= 24):
            return False, "single_char_clutter"
        if n == 2 and (mp < 0.78 or fp < 0.50 or max(bbox[2], bbox[3]) <= 18):
            return False, "two_char_clutter"
        if n <= 3 and (fp < 0.55 or (mp < 0.70 and fp < 0.70)):
            return False, "short_low_conf_clutter"
    else:
        if mp < CLUTTER_MIN_MEAN_PROB_FORCED:
            return False, "low_mean_prob_forced"
        if n == 1 and mp < 0.75:
            return False, "single_char_clutter_forced"

    return True, "keep"


def _suppress_nested_lines(
    lines: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Suppress duplicate sub-boxes contained strictly inside a larger surviving line box,
    using exact convex polygon intersection (so tilted diagonal neighbors never collide!).
    Returns (kept, suppressed).
    """
    if len(lines) <= 1:
        return lines, []

    quads = [np.asarray(ln["orig_quad"], dtype=np.float32) for ln in lines]
    areas = [max(1.0, r1._poly_area(q)) for q in quads]

    kept: List[Dict[str, Any]] = []
    suppressed: List[Dict[str, Any]] = []
    for i, a in enumerate(lines):
        qa = quads[i]
        aa = areas[i]
        na = len(a.get("chars") or [])
        mpa = float(a.get("mean_char_prob", 0.0))
        is_nested = False
        for j, b in enumerate(lines):
            if i == j:
                continue
            ab = areas[j]
            if ab < NESTED_AREA_RATIO * aa:
                continue
            nb = len(b.get("chars") or [])
            mpb = float(b.get("mean_char_prob", 0.0))
            if nb < na or (mpb < mpa - 0.15 and b.get("status") != "OK"):
                continue
            try:
                inter, _ = cv2.intersectConvexConvex(qa, quads[j])
            except Exception:
                inter = 0.0
            if (float(inter) / aa) >= NESTED_CONTAIN_THR:
                is_nested = True
                break
        if is_nested:
            suppressed.append(a)
        else:
            kept.append(a)
    return kept, suppressed


# ----------------------------------------------------------------------------
# Portrait signs and multi-line boxes
# ----------------------------------------------------------------------------
def _active_bands(active: np.ndarray) -> List[Tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def repack_vertical_stacked_pil(pil: Image.Image) -> Optional[Tuple[Image.Image, int]]:
    """Read upright glyphs top to bottom, preserving their natural aspect."""
    w, h = pil.size
    if w < 4 or h < 8:
        return None
    bezel = int(0.12 * w) if w >= 24 else 0
    gray = np.asarray(pil.convert("L"), np.float32)[:, bezel:w - bezel]
    roi_w = gray.shape[1]
    # Suppress screen texture and retain only the higher-contrast polarity,
    # so dark bezel pixels don't join adjacent neon letters.
    gray = cv2.GaussianBlur(gray, (0, 0), min(2.0, roi_w / 48.0))
    delta = gray - np.median(gray)
    lo, hi = np.percentile(delta, [1, 99])
    mask = (delta if hi >= -lo else -delta) >= max(5, np.percentile(np.abs(delta), 86))
    density = cv2.GaussianBlur(mask.mean(axis=1), (1, 5), 0).ravel()
    bands = []

    def split_band(y0: int, y1: int) -> None:
        height = y1 - y0
        if height > 1.55 * roi_w:
            margin = max(1, int(0.22 * height))
            valley = density[y0 + margin:y1 - margin]
            cut = y0 + margin + int(np.argmin(valley))
            split_band(y0, cut)
            split_band(cut, y1)
        elif height >= max(3, 0.22 * roi_w):
            bands.append((y0, y1))

    for a, b in _active_bands(density >= 0.018):
        split_band(a, b)
    if len(bands) < 2:
        return None

    rgb = np.asarray(pil.convert("RGB"))
    cell_h, pad_x = 64, 12
    cells = []
    for y0, y1 in bands:
        xs = np.flatnonzero(mask[y0:y1].mean(axis=0) > 0.04)
        if not len(xs):
            continue
        x0, x1 = max(0, bezel + xs[0] - 4), min(w, bezel + xs[-1] + 5)
        glyph = rgb[max(0, y0 - 4):y1 + 4, x0:x1]
        cell_w = max(1, round(cell_h * glyph.shape[1] / glyph.shape[0]))
        interp = cv2.INTER_AREA if glyph.shape[0] > cell_h else cv2.INTER_CUBIC
        cells.append(cv2.resize(glyph, (cell_w, cell_h), interpolation=interp))
    if len(cells) < 2:
        return None
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    bg = tuple(int(v) for v in np.median(border, axis=0))
    width = pad_x + sum(cell.shape[1] + pad_x for cell in cells)
    canvas = Image.new("RGB", (width, cell_h + 16), bg)
    x = pad_x
    for cell in cells:
        canvas.paste(Image.fromarray(cell), (x, 8))
        x += cell.shape[1] + pad_x
    return canvas, len(cells)


def _select_vertical_orientation(
    item: Dict[str, Any], registry: Route2ModelRegistry, forced_font: Optional[str],
) -> None:
    """Score each reading direction once. Never flip a hypothesis by 180°."""
    pil = item["crop_pil"]
    views = []
    packed = repack_vertical_stacked_pil(pil)
    if packed:
        views.append(("stacked", packed[0]))
    views.extend([("rot90_cw", pil.transpose(Image.Transpose.ROTATE_270)),
                  ("rot90_ccw", pil.transpose(Image.Transpose.ROTATE_90))])
    probs = run_font_router_batch(registry, [im for _, im in views])
    best_score = -1.0
    for index, (mode, view) in enumerate(views):
        row = probs[index] if probs else {}
        wp = 1.0 - row.get("normal_ui", 0.0) - row.get("pseudo_ood", 0.0)
        fid = forced_font or (max(ls.WUWA_FONT_IDS, key=lambda f: row.get(f, 0.0)) if row else None)
        rec = _run_rec_onnx_auto_width(registry, fid, view) if fid and registry.has_recognizer(fid) else None
        mp = rec["ctc"].mean_char_prob if rec and rec["ctc"].text.strip() else 0.0
        score = 0.45 * wp + 0.55 * mp
        if score > best_score:
            best_score = score
            item.update(vertical_mode=mode, crop_pil=view, vertical_rec={fid: rec}, vertical_probs=row)


def split_horizontal_paragraph_pil(
    pil: Image.Image, *, relaxed: bool = False,
) -> List[Tuple[Image.Image, Tuple[float, float]]]:
    """Return strips with half-open fractional y ranges. Keep uncertain crops intact."""
    w, h = pil.size
    whole = [(pil, (0.0, 1.0))]
    if h < (28 if relaxed else 40) or w < (1.0 if relaxed else 1.2) * h:
        return whole

    # Ignore thin selection frames. Estimate the background from quiet rows
    # and use row density to avoid mistaking isolated bright pixels for text.
    edge = max(1, int(0.02 * w))
    gray = np.asarray(pil.convert("L"))[:, edge:w - edge]
    dev = cv2.absdiff(gray, int(np.median(gray)))
    k = int(0.95 * (dev.shape[1] - 1))
    p95 = np.partition(dev, k, axis=1)[:, k]
    base, high = np.percentile(p95, [15, 90])
    if high - base < 8:
        return whole
    ink = dev > base + 0.40 * (high - base)
    density = cv2.GaussianBlur(ink.mean(axis=1), (1, 3), 0).ravel()
    density[:max(2, h // 32)] = density[-max(2, h // 32):] = 0
    peak = np.percentile(density, 94)
    if peak < 0.06:
        return whole
    bands = [(a, b) for a, b in _active_bands(density >= peak * 0.18)
             if b - a >= max(4, h * 0.035)]
    if not 2 <= len(bands) <= 12:
        return whole
    heights = [b - a for a, b in bands]
    if max(heights) > 2.0 * min(heights):
        return whole
    for a, b in bands:
        xs = np.flatnonzero(ink[a:b].mean(axis=0) >= 0.15)
        if not len(xs) or xs[-1] - xs[0] + 1 < (2.0 if relaxed else 3.0) * (b - a):
            return whole
        # A border or a single continuous rule isn't a row of glyphs.
        if np.max(density[a:b]) < 0.35 * peak or np.mean(density[a:b]) > 0.85:
            return whole
    for (a, b), (c, d) in zip(bands, bands[1:]):
        local_peak = min(density[a:b].max(), density[c:d].max())
        if c - b < max(2, min(heights) * 0.18) or density[b:c].min() >= 0.25 * local_peak:
            return whole

    result = []
    for i, (a, b) in enumerate(bands):
        pad = max(2, round(0.22 * (b - a)))
        y0 = max((bands[i - 1][1] + a) // 2 if i else 0, a - pad)
        y1 = min((b + bands[i + 1][0]) // 2 if i + 1 < len(bands) else h, b + pad)
        result.append((pil.crop((0, y0, w, y1)), (y0 / h, y1 / h)))
    return result


def _split_paragraph_candidates(items: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    if mode == "off":
        return items
    result = []
    for item in items:
        pil = item["crop_pil"]
        if item["raw_h"] < (28 if mode == "on" else 40) or item["raw_w"] < item["raw_h"]:
            result.append(item)
            continue
        parts = split_horizontal_paragraph_pil(pil, relaxed=mode == "on")
        if len(parts) == 1:
            result.append(item)
            continue
        for strip, (start, end) in parts:
            y0, y1 = round(start * pil.height), round(end * pil.height)
            quad = r1.map_strip_box_to_orig_quad(
                item["M_inv"], 0, y0, pil.width - 1, y1 - 1, pil.width, pil.height
            )
            _, _, raw_w, raw_h = r1.quad_axes(quad)
            if raw_h < 14.0:
                # Manual micro paragraphs bypass the detector's strip upscaling.
                scale = min(4.0, r1.TARGET_MIN_STRIP_H / strip.height, r1.MICRO_TEXT_MAX_OUT_W / strip.width)
                if scale > 1:
                    rgb = cv2.resize(np.asarray(strip), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                    strip = Image.fromarray(r1._sharpen_micro_text(rgb))
            dst = r1._bbox_to_quad([0, 0, strip.width - 1, strip.height - 1])
            result.append(dict(
                quad=quad, padded_quad=quad, crop_pil=strip, raw_w=raw_w, raw_h=raw_h,
                M=cv2.getPerspectiveTransform(quad, dst), M_inv=cv2.getPerspectiveTransform(dst, quad),
                rec_text="", rec_score=0.0, rec_rot180=False, paragraph_row=True,
            ))
    return result


def _whole_image_to_candidates(pil: Image.Image, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    W, H = pil.size
    lines = []
    if H <= 1.45 * W:
        import wuwa_font as wf

        ink, info = wf.ink_mask_from_image(pil, roi=None, prep="flat")
        lines = wf.find_lines(ink > 0.30) if not info.get("complex_bg", False) else []
    # Legacy single-line trim only. All multi-row boxes share the same
    # paragraph policy, including explicit --split-paragraphs off.
    x0, y0, x1, y1 = 0, 0, W - 1, H - 1
    if len(lines) == 1:
        ln = lines[0]
        x0, y0 = max(0, ln["x0"] - 8), max(0, ln["y0"] - 8)
        x1, y1 = min(W - 1, ln["x1"] + 8), min(H - 1, ln["y1"] + 8)
    q = r1._bbox_to_quad([x0, y0, x1 - x0, y1 - y0])
    return [{
        "quad": q,
        "padded_quad": q,
        "crop_pil": pil.crop((x0, y0, x1 + 1, y1 + 1)),
        "crop_bgr": img_bgr[y0:y1 + 1, x0:x1 + 1].copy(),
        "M": np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float32),
        "M_inv": np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], np.float32),
        "scale": 1.0,
        "raw_w": float(x1 - x0 + 1),
        "raw_h": float(y1 - y0 + 1),
        "rec_text": "",
        "rec_score": 0.0,
        "rec_rot180": False,
    }]


def _sideways_sign_probe(
    pil: Image.Image, img_bgr: np.ndarray, quads: List[np.ndarray],
    registry: Route2ModelRegistry, forced_font: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Check an independent sideways reading when DBNet found mixed fragments.

    A sideways line can include broad, short glyphs. Never merge those boxes
    into a stack. Require a column of compact fragments and a confident
    whole-image quarter turn before replacing the individual detections.
    """
    w, h = pil.size
    compact = []
    for q in quads:
        _, _, bw, bh = r1.quad_to_bbox(q, w, h)
        if bw <= 1.8 * bh:
            compact.append(q)
    if len(compact) == len(quads) or not r1._is_single_glyph_column(compact, w, h):
        return None
    item = _whole_image_to_candidates(pil, img_bgr)[0]
    _select_vertical_orientation(item, registry, forced_font)
    if item["vertical_mode"] == "stacked":
        return None
    fid, rec = next(iter(item["vertical_rec"].items()))
    if not rec or rec["ctc"].mean_char_prob < LINE_OK_MEAN_PROB:
        return None
    if not forced_font and item["vertical_probs"].get(fid, 0) < LINE_OK_FONT_PROB:
        return None
    if len(rec["ctc"].text.replace(" ", "")) < 3:
        return None
    return item


# ----------------------------------------------------------------------------
# Shared Stage 4a + 4b Decoding Helper (Primary & Micro-Text Rescue Candidates)
# ----------------------------------------------------------------------------
def _decode_candidates_stage4(
    cand_items: List[Dict[str, Any]],
    registry: Route2ModelRegistry,
    font_names: Dict[str, str],
    forced_font: Optional[str],
    filter_ui_mode: str,
    font_vote_mode: str,
    img_w: int,
    img_h: int,
    debug_dir: Optional[str] = None,
    debug_prefix: str = "cand",
    micro_ui_rescue: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], float, float]:
    """
    Run Stage 4a (Font Router + OOD/UI Gate + Doc Font Voting) and Stage 4b
    (Specialist ONNX CTC + Long-Line Stitching + Deshear TTA + Neural Clutter Filter)
    on a list of rectified candidate items.
    Returns (kept_lines, local_ui_filtered, local_dropped, t_route_ms, t_decode_ms).
    """
    t_route = 0.0
    t_decode = 0.0
    kept_lines: List[Dict[str, Any]] = []
    local_ui: List[Dict[str, Any]] = []
    local_dropped: List[Dict[str, Any]] = []

    if not cand_items:
        return kept_lines, local_ui, local_dropped, t_route, t_decode

    surviving_items: List[Dict[str, Any]] = []
    deshear_stage4a_queue: List[Tuple[Dict[str, Any], Dict[str, float], Dict[str, Any]]] = []
    router_available = registry.has_router()

    # Keep the single original router batch for horizontal strips. A portrait
    # candidate already has both router and specialist outputs from scoring.
    horizontal = []
    for item in cand_items:
        if item["raw_h"] <= 1.45 * item["raw_w"]:
            horizontal.append(item["crop_pil"])
            continue
        if "vertical_mode" in item:
            continue
        t_v = time.perf_counter()
        _select_vertical_orientation(item, registry, forced_font)
        t_decode += (time.perf_counter() - t_v) * 1000.0

    routed_list = None
    if router_available and (forced_font is None or filter_ui_mode == "auto"):
        t_r0 = time.perf_counter()
        routed_list = run_font_router_batch(registry, horizontal) if horizontal else []
        if len(horizontal) != len(cand_items):
            rows = iter(routed_list or [])
            routed_list = [it["vertical_probs"] if "vertical_mode" in it else next(rows) for it in cand_items]
        t_route += (time.perf_counter() - t_r0) * 1000.0

    # ---- Stage 4a: Font Routing & Router OOD/UI Gating ----
    if forced_font is not None:
        locked_probs = {fid: (1.0 if fid == forced_font else 0.0) for fid in ls.WUWA_FONT_IDS}
        locked_probs["normal_ui"] = 0.0
        locked_probs["pseudo_ood"] = 0.0
        for idx_c, it in enumerate(cand_items):
            if routed_list is not None:
                rprobs = routed_list[idx_c]
                p_ui = float(rprobs.get("normal_ui", 0.0))
                p_ood = float(rprobs.get("pseudo_ood", 0.0))
                wp = max(0.0, min(1.0, 1.0 - p_ui - p_ood))
                if p_ui >= ROUTER_UI_DROP_THRESH:
                    local_ui.append({
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in it["quad"]],
                        "bbox": r1.quad_to_bbox(it["quad"], img_w, img_h),
                        "rec_text": it.get("rec_text", ""),
                        "rec_score": round(float(it.get("rec_score", 0.0)), 4),
                        "router_ui_prob": round(p_ui, 4),
                        "reason": "router_ui_filtered",
                    })
                    continue
                if p_ood >= ROUTER_OOD_DROP_THRESH:
                    local_dropped.append({
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in it["quad"]],
                        "bbox": r1.quad_to_bbox(it["quad"], img_w, img_h),
                        "router_ood_prob": round(p_ood, 4),
                        "router_ui_prob": round(p_ui, 4),
                        "wuwa_prob": round(wp, 4),
                        "reason": "router_pseudo_ood",
                    })
                    continue
                it["router_probs"] = dict(locked_probs)
                it["voted_probs"] = dict(locked_probs)
                it["wuwa_prob"] = wp
            else:
                it["router_probs"] = dict(locked_probs)
                it["voted_probs"] = dict(locked_probs)
                it["wuwa_prob"] = 1.0
            surviving_items.append(it)
    elif router_available:
        for it, rprobs in zip(cand_items, routed_list or []):
            p_ui = float(rprobs.get("normal_ui", 0.0))
            p_ood = float(rprobs.get("pseudo_ood", 0.0))
            wp = max(0.0, min(1.0, 1.0 - p_ui - p_ood))
            if filter_ui_mode == "auto" and p_ui >= ROUTER_UI_DROP_THRESH:
                local_ui.append({
                    "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in it["quad"]],
                    "bbox": r1.quad_to_bbox(it["quad"], img_w, img_h),
                    "rec_text": it.get("rec_text", ""),
                    "rec_score": round(float(it.get("rec_score", 0.0)), 4),
                    "router_ui_prob": round(p_ui, 4),
                    "reason": "router_ui_filtered",
                })
                continue
            if p_ood >= ROUTER_OOD_DROP_THRESH or wp < ROUTER_MIN_WUWA_PROB:
                drop_rec = {
                    "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in it["quad"]],
                    "bbox": r1.quad_to_bbox(it["quad"], img_w, img_h),
                    "router_ood_prob": round(p_ood, 4),
                    "router_ui_prob": round(p_ui, 4),
                    "wuwa_prob": round(wp, 4),
                    "reason": "router_pseudo_ood" if p_ood >= ROUTER_OOD_DROP_THRESH else "router_low_wuwa",
                }
                sw_c, sh_c = it["crop_pil"].size
                raw_h_c = float(it.get("raw_h", sh_c))
                # Only try deshear Stage 4a rescue on borderline low-wuwa strips (NOT hard pseudo_ood >= 0.72)
                if (
                    p_ood < ROUTER_OOD_DROP_THRESH
                    and "vertical_mode" not in it
                    and p_ui < 0.50
                    and sh_c > 0
                    and raw_h_c >= DESHEAR_MIN_RAW_H
                    and (float(sw_c) / float(sh_c)) >= DESHEAR_MIN_ASPECT
                ):
                    deshear_stage4a_queue.append((it, rprobs, drop_rec))
                else:
                    local_dropped.append(drop_rec)
                continue
            it["router_probs"] = rprobs
            it["voted_probs"] = dict(rprobs)
            it["wuwa_prob"] = wp
            surviving_items.append(it)

        if font_vote_mode == "auto" and len(surviving_items) >= 2:
            apply_neural_doc_font_voting(surviving_items)
    else:
        for it in cand_items:
            it["router_probs"] = None
            it["voted_probs"] = None
            it["wuwa_prob"] = None
            surviving_items.append(it)

    def _accept_or_filter_line(cand_ln: Dict[str, Any]) -> bool:
        if cand_ln.get("rec_backend") == "onnx":
            keep_ln, drop_reason = _filter_neural_line_noise(
                cand_ln, filter_ui_mode=filter_ui_mode, forced_font=forced_font,
                micro_ui_rescue=micro_ui_rescue,
            )
            if not keep_ln:
                if drop_reason.startswith("standard_ui"):
                    local_ui.append({
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in cand_ln["orig_quad"]],
                        "bbox": cand_ln["orig_bbox"],
                        "rec_text": cand_ln["ui_rec_raw"]["text"],
                        "rec_score": cand_ln["ui_rec_raw"]["score"],
                        "reason": drop_reason,
                    })
                else:
                    local_dropped.append({
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in cand_ln["orig_quad"]],
                        "bbox": cand_ln["orig_bbox"],
                        "font": cand_ln["font"],
                        "text": cand_ln["text"],
                        "wuwa_prob": cand_ln["wuwa_prob"],
                        "mean_char_prob": round(float(cand_ln["mean_char_prob"]), 4),
                        "reason": drop_reason,
                        "ui_rec_raw": cand_ln["ui_rec_raw"],
                    })
                return False
        kept_lines.append(cand_ln)
        return True

    # ---- Stage 4b: Specialist ONNX Recognition (+ Top-2 Dual-Run + Deshear TTA + Partial-Model Fallback) ----
    for ci, item in enumerate(surviving_items):
        if debug_dir:
            item["crop_pil"].save(os.path.join(debug_dir, "%s_%02d_rect.png" % (debug_prefix, ci + 1)))

        t_d0 = time.perf_counter()
        vprobs = item.get("voted_probs")
        wp = item.get("wuwa_prob")

        if forced_font is not None:
            target_fonts = [(forced_font, 1.0)]
            dual_run = False
            top1_fprob = 1.0
        elif vprobs is not None:
            ranked7 = sorted(
                ((fid, float(vprobs.get(fid, 0.0))) for fid in ls.WUWA_FONT_IDS),
                key=lambda kv: -kv[1],
            )
            f1, p1 = ranked7[0]
            f2, p2 = ranked7[1]
            top1_fprob = p1
            dual_run = (p1 < DUAL_RUN_TOP1_THRESH) or ((p1 - p2) < DUAL_RUN_MARGIN_THRESH)
            target_fonts = [(f1, p1), (f2, p2)] if dual_run else [(f1, p1)]
        else:
            fb_lines = _run_route1_fallback_for_strip(
                item, None, None, None, forced_font, filter_ui_mode, img_w, img_h, len(surviving_items)
            )
            kept_lines.extend(fb_lines)
            t_decode += (time.perf_counter() - t_d0) * 1000.0
            continue

        best_choice: Optional[Tuple[float, List[Dict[str, Any]]]] = None
        for fid, rprob in target_fonts:
            if registry.has_recognizer(fid):
                if "vertical_mode" in item:
                    rec_out = item["vertical_rec"].get(fid) or _run_rec_onnx_auto_width(registry, fid, item["crop_pil"])
                else:
                    rec_out = run_rec_onnx_with_rot180(registry, fid, item["crop_pil"], allow_rot180=True)
                if rec_out is None:
                    continue
                rec_line = _build_neural_line_record(
                    item=item,
                    font_id=fid,
                    font_name=font_names.get(fid, fid),
                    rec_out=rec_out,
                    font_probs_9=vprobs,
                    wuwa_prob=float(wp if wp is not None else 1.0),
                    forced_font=forced_font,
                    dual_run_used=dual_run,
                    img_w=img_w,
                    img_h=img_h,
                )
                if rec_line is None:
                    continue
                score = 0.4 * float(rprob) + 0.6 * float(rec_line["mean_char_prob"])
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, [rec_line])
            else:
                fb_lines = _run_route1_fallback_for_strip(
                    item, fid, vprobs, wp, forced_font, filter_ui_mode, img_w, img_h, len(surviving_items)
                )
                if not fb_lines:
                    continue
                mean_p = float(np.mean([ln["mean_char_prob"] for ln in fb_lines]))
                score = 0.4 * float(rprob) + 0.6 * mean_p
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, fb_lines)

        # Low-confidence extreme-shear deshear TTA rescue (never hurts clean upright lines)
        sw_i, sh_i = item["crop_pil"].size
        raw_h_i = float(item.get("raw_h", sh_i))
        if ("vertical_mode" not in item and sh_i > 0 and raw_h_i >= DESHEAR_MIN_RAW_H
                and (float(sw_i) / float(sh_i)) >= DESHEAR_MIN_ASPECT):
            orig_ln = (
                best_choice[1][0]
                if (best_choice is not None and len(best_choice[1]) == 1 and best_choice[1][0].get("rec_backend") == "onnx")
                else None
            )
            orig_mp = float(orig_ln["mean_char_prob"]) if orig_ln is not None else 0.0
            orig_wp = float(wp) if wp is not None else 1.0
            ambig_router = (forced_font is None) and (orig_wp < LINE_OK_WUWA_PROB or top1_fprob < LINE_OK_FONT_PROB)
            orig_is_fail = orig_ln is not None and orig_ln.get("status") == "FAIL"
            should_deshear = (
                (best_choice is None)
                or (orig_ln is not None and orig_mp < DESHEAR_TRIGGER_MEAN_PROB)
                or (orig_ln is not None and (ambig_router or orig_is_fail) and orig_mp < DESHEAR_AMBIG_MEAN_PROB)
            )
            if should_deshear:
                rescued_ln = _try_deshear_rescue(
                    registry=registry,
                    item=item,
                    orig_line=orig_ln,
                    orig_mean_prob=orig_mp,
                    font_names=font_names,
                    forced_font=forced_font,
                    img_w=img_w,
                    img_h=img_h,
                    is_stage4a_rescue=False,
                )
                if rescued_ln is not None:
                    best_choice = (1.0, [rescued_ln])

        t_decode += (time.perf_counter() - t_d0) * 1000.0

        if best_choice is None:
            local_dropped.append({
                "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in item["quad"]],
                "bbox": r1.quad_to_bbox(item["quad"], img_w, img_h),
                "wuwa_prob": None if wp is None else round(float(wp), 4),
                "reason": "ctc_empty",
                "ui_rec_raw": {
                    "text": item.get("rec_text", ""),
                    "score": round(float(item.get("rec_score", 0.0)), 4),
                },
            })
        else:
            for cand_ln in best_choice[1]:
                if "vertical_mode" in item:
                    cand_ln["vertical_mode"] = item["vertical_mode"]
                    cand_ln["notes"].append("vertical_mode=" + item["vertical_mode"])
                _accept_or_filter_line(cand_ln)

    # ---- Stage 4b-bis: Deshear TTA rescue for multi-char strips with borderline low wuwa_prob ----
    if deshear_stage4a_queue:
        # Share document dominant font hint if primary surviving lines established one
        doc_font_hint: Optional[str] = None
        if kept_lines:
            f_counts: Dict[str, int] = {}
            for ln in kept_lines:
                f_counts[ln["font"]] = f_counts.get(ln["font"], 0) + len(ln.get("chars") or [])
            if f_counts:
                doc_font_hint = max(f_counts.items(), key=lambda kv: kv[1])[0]

        for it, orig_rprobs, drop_rec in deshear_stage4a_queue:
            t_d0 = time.perf_counter()
            if doc_font_hint and not it.get("doc_vote_font"):
                it["doc_vote_font"] = doc_font_hint
            # Compute baseline mean_char_prob on unsheared strip so +0.08 gain is strictly verified
            base_font = forced_font or max(ls.WUWA_FONT_IDS, key=lambda fid: float(orig_rprobs.get(fid, 0.0)))
            base_mp = 0.0
            if registry.has_recognizer(base_font):
                base_rec = run_rec_onnx_with_rot180(registry, base_font, it["crop_pil"], allow_rot180=False)
                if base_rec is not None:
                    base_mp = float(base_rec["ctc"].mean_char_prob)
            rescued_ln = _try_deshear_rescue(
                registry=registry,
                item=it,
                orig_line=None,
                orig_mean_prob=base_mp,
                font_names=font_names,
                forced_font=forced_font,
                img_w=img_w,
                img_h=img_h,
                is_stage4a_rescue=True,
            )
            t_decode += (time.perf_counter() - t_d0) * 1000.0
            if rescued_ln is not None:
                if not _accept_or_filter_line(rescued_ln):
                    # Already recorded in local_ui / local_dropped by _accept_or_filter_line
                    pass
            else:
                local_dropped.append(drop_rec)

    return kept_lines, local_ui, local_dropped, t_route, t_decode


# ----------------------------------------------------------------------------
# Main Route 2 Pipeline
# ----------------------------------------------------------------------------
def decode_route2(
    image_path: str,
    out_dir: Optional[str] = None,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    detect_mode: str = "auto",
    filter_ui_mode: str = "auto",
    font: str = "auto",
    font_vote_mode: str = "auto",
    micro_text_mode: str = "auto",
    save_debug: bool = False,
    split_paragraphs: str = "auto",
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    t_detect = 0.0
    t_rectify = 0.0
    t_ui_filter = 0.0
    t_route = 0.0
    t_decode = 0.0

    meta = _load_meta()
    forced_font = _resolve_font_id(meta, font)
    font_names = {f["id"]: f["name"] for f in meta["fonts"]}
    registry = get_model_registry(models_dir)
    # The neural router checks longer strips for normal UI. Retain flipped
    # PaddleOCR retries for short glyphs/digits, even at very low upright scores.
    ui_retry_max_aspect = 2.0 if registry.has_router() and filter_ui_mode == "auto" else 10.0

    pil = _load_rgb(image_path)
    W, H = pil.size
    img_bgr = cv2.cvtColor(np.asarray(pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.abspath(out_dir or os.path.join(os.getcwd(), "wuwa_out", stem))
    os.makedirs(out_dir, exist_ok=True)
    debug_dir = os.path.join(out_dir, "debug") if save_debug else None
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)

    raw_boxes_count = 0
    raw_quads_all: List[np.ndarray] = []
    ui_filtered_boxes: List[Dict[str, Any]] = []
    dropped_boxes: List[Dict[str, Any]] = []
    kept_lines: List[Dict[str, Any]] = []
    fallback_used = False
    rescue_pass: Optional[str] = None
    merged_count = 0
    micro_text_triggered = False

    def _run_micro_text_extraction() -> List[Dict[str, Any]]:
        nonlocal t_detect, t_rectify, t_ui_filter, raw_boxes_count, merged_count, rescue_pass, micro_text_triggered
        micro_text_triggered = True
        ocr = r1.get_ocr_engine()
        t_m0 = time.perf_counter()
        ui_bboxes = [u["bbox"] for u in ui_filtered_boxes if u.get("bbox")]
        micro_quads = r1.rescue_micro_text_tiled(
            ocr=ocr,
            img_bgr=img_bgr,
            existing_quads=raw_quads_all,
            ui_bboxes=ui_bboxes,
            scale=2.0,
        )
        t_detect += (time.perf_counter() - t_m0) * 1000.0
        if not micro_quads:
            return []
        raw_boxes_count += len(micro_quads)
        raw_quads_all.extend(micro_quads)
        rescue_pass = (
            "micro_text_2x"
            if rescue_pass is None
            else (rescue_pass + "+micro_text_2x")
        )
        m_cands, m_ui, m_merges, dt_r, dt_u = r1.rectify_and_filter_quads(
            ocr=ocr,
            img_bgr=img_bgr,
            quads_in=micro_quads,
            img_w=W,
            img_h=H,
            filter_ui_mode=filter_ui_mode,
            pad_x_frac=R2_PAD_X_FRAC,
            pad_y_frac=R2_PAD_Y_FRAC,
            pad_x_max=R2_PAD_X_MAX,
            pad_y_max=R2_PAD_Y_MAX,
            min_raw_side=r1.MICRO_TEXT_MIN_RAW_SIDE,
            min_raw_area=r1.MICRO_TEXT_MIN_RAW_AREA,
            max_scale=r1.MICRO_TEXT_MAX_SCALE,
            max_out_w=r1.MICRO_TEXT_MAX_OUT_W,
            ui_retry_max_aspect=ui_retry_max_aspect,
            preserve_portrait=True,
            merge_collinear=False,  # already merged across tile boundaries in rescue_micro_text_tiled
        )
        t_rectify += dt_r
        t_ui_filter += dt_u
        merged_count += m_merges
        ui_filtered_boxes.extend(m_ui)
        return m_cands

    # ---- Stage 1 + 2 + 3a: Reuse Route 1 Candidate Extraction (+ Route 2.5 Strong-CLAHE Rescue) ----
    if detect_mode == "none":
        backend = "none"
        cand_items = _whole_image_to_candidates(pil, img_bgr)
        raw_boxes_count = len(cand_items)
    else:
        backend = "rapidocr"
        ext = r1.extract_candidates(
            pil,
            img_bgr,
            filter_ui_mode=filter_ui_mode,
            pad_x_frac=R2_PAD_X_FRAC,
            pad_y_frac=R2_PAD_Y_FRAC,
            pad_x_max=R2_PAD_X_MAX,
            pad_y_max=R2_PAD_Y_MAX,
            single_line_banner_only=False,
            enable_low_contrast_rescue=True,
            ui_retry_max_aspect=ui_retry_max_aspect,
            preserve_portrait=True,
        )
        cand_items = ext["cand_items"]
        raw_quads_all = list(ext.get("raw_quads") or [])
        ui_filtered_boxes.extend(ext["ui_filtered_boxes"])
        raw_boxes_count = ext["raw_boxes"]
        rescue_pass = ext["rescue_pass"]
        merged_count = ext["merged_fragments"]
        t_detect += ext["timing_ms"]["detect"]
        t_rectify += ext["timing_ms"]["rectify"]
        t_ui_filter += ext["timing_ms"]["ui_filter"]

        # When `--micro-text on`, always augment candidates with 2x tiled micro-text pass
        if micro_text_mode == "on":
            micro_cands = _run_micro_text_extraction()
            cand_items.extend(micro_cands)

        # Graceful detection fallback if RapidOCR finds 0 boxes in --detect auto
        if detect_mode == "auto" and raw_boxes_count == 0 and not cand_items:
            cand_items = _whole_image_to_candidates(pil, img_bgr)
            fallback_used = True
        elif detect_mode == "auto" and H > 1.45 * W and len(raw_quads_all) >= 3:
            t_probe = time.perf_counter()
            sideways = _sideways_sign_probe(pil, img_bgr, raw_quads_all, registry, forced_font)
            t_decode += (time.perf_counter() - t_probe) * 1000.0
            if sideways is not None:
                cand_items = [sideways]
                rescue_pass = "sideways_sign"

    t_split = time.perf_counter()
    cand_items = _split_paragraph_candidates(cand_items, split_paragraphs)
    t_rectify += (time.perf_counter() - t_split) * 1000.0
    candidate_boxes_count = len(cand_items)
    paragraph_rows = [it for it in cand_items if it.get("paragraph_row")]

    # ---- Stage 4: Font Routing + Specialist ONNX Recognition (+ Long-Line Stitching + Deshear TTA) ----
    if cand_items:
        p_kept, p_ui, p_drop, dt_rt, dt_dc = _decode_candidates_stage4(
            cand_items=cand_items,
            registry=registry,
            font_names=font_names,
            forced_font=forced_font,
            filter_ui_mode=filter_ui_mode,
            font_vote_mode=font_vote_mode,
            img_w=W,
            img_h=H,
            debug_dir=debug_dir,
            debug_prefix="cand",
        )
        kept_lines.extend(p_kept)
        ui_filtered_boxes.extend(p_ui)
        dropped_boxes.extend(p_drop)
        t_route += dt_rt
        t_decode += dt_dc

    # ---- Multi-Scale 2x Tiled Micro-Text Rescue (`--micro-text auto`) ----
    # Zero latency penalty on normal images: triggers ONLY when primary Stage 4 yields 0 kept lines!
    if (
        detect_mode != "none"
        and micro_text_mode == "auto"
        and (len(cand_items) == 0 or len(kept_lines) == 0)
    ):
        micro_cands = _run_micro_text_extraction()
        if micro_cands:
            t_split = time.perf_counter()
            micro_cands = _split_paragraph_candidates(micro_cands, split_paragraphs)
            t_rectify += (time.perf_counter() - t_split) * 1000.0
            paragraph_rows.extend(it for it in micro_cands if it.get("paragraph_row"))
            candidate_boxes_count += len(micro_cands)
            m_kept, m_ui, m_drop, dt_rt2, dt_dc2 = _decode_candidates_stage4(
                cand_items=micro_cands,
                registry=registry,
                font_names=font_names,
                forced_font=forced_font,
                filter_ui_mode=filter_ui_mode,
                font_vote_mode=font_vote_mode,
                img_w=W,
                img_h=H,
                debug_dir=debug_dir,
                debug_prefix="micro",
                micro_ui_rescue=filter_ui_mode == "auto" and bool(ui_filtered_boxes),
            )
            kept_lines.extend(m_kept)
            ui_filtered_boxes.extend(m_ui)
            dropped_boxes.extend(m_drop)
            t_route += dt_rt2
            t_decode += dt_dc2

    # ---- Polygon-Exact Nested Sub-Box Suppression ----
    kept_lines, nested_suppressed = _suppress_nested_lines(kept_lines)
    for sup_ln in nested_suppressed:
        dropped_boxes.append({
            "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in sup_ln["orig_quad"]],
            "bbox": sup_ln["orig_bbox"],
            "font": sup_ln["font"],
            "text": sup_ln["text"],
            "wuwa_prob": sup_ln["wuwa_prob"],
            "mean_char_prob": round(float(sup_ln["mean_char_prob"]), 4),
            "reason": "nested_subbox",
        })

    # ---- Reading Order & Numbering ----
    kept_lines = r1.sort_lines_reading_order(kept_lines)
    for li, ln in enumerate(kept_lines):
        ln["line_index"] = li

    # ---- Overall Status & Text ----
    if not kept_lines:
        overall_status = "EMPTY"
        full_text = ""
    else:
        overall_status = "OK"
        for ln in kept_lines:
            st = ln["status"]
            if STATUS_RANK[st] > STATUS_RANK[overall_status]:
                overall_status = st
        full_text = "\n".join(ln["text"] for ln in kept_lines)

    # ---- Write Artifacts ----
    overlay_path = os.path.abspath(os.path.join(out_dir, "overlay.png"))
    # Outline split rows even if the router or CTC rejected them. The green,
    # orange and red accepted-line annotations are drawn on top.
    r1.write_route1_overlay(pil, kept_lines, ui_filtered_boxes + paragraph_rows, overlay_path)
    all_lines_path, needs_review_path = write_route2_line_and_review_artifacts(
        kept_lines, out_dir
    )

    if debug_dir:
        with open(os.path.join(debug_dir, "dropped_boxes.json"), "w", encoding="utf-8") as f:
            json.dump(dropped_boxes, f, ensure_ascii=False, indent=2)

    total_ms = (time.perf_counter() - t_start) * 1000.0

    # Serialize clean JSON lines
    lines_json: List[Dict[str, Any]] = []
    for ln in kept_lines:
        q = np.asarray(ln["orig_quad"], dtype=np.float32)
        lines_json.append({
            "line": ln["line_index"] + 1,
            "bbox": [int(v) for v in ln["orig_bbox"]],
            "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in q],
            "font": ln["font"],
            "font_name": ln["font_name"],
            "font_scores": ln["font_scores"],
            "font_margin": ln["font_margin"],
            "font_probs": ln["font_probs"],
            "wuwa_prob": ln["wuwa_prob"],
            "text": ln["text"],
            "raw_text": ln["raw_text"],
            "status": ln["status"],
            "notes": ln["notes"],
            "mean_char_prob": round(float(ln["mean_char_prob"]), 6),
            **({"vertical_mode": ln["vertical_mode"]} if "vertical_mode" in ln else {}),
            "cells": ln["cells"],
            "chars": ln["chars"],
            "prep_used": ln["prep_used"],
            "rec_backend": ln["rec_backend"],
            "ui_rec_raw": ln["ui_rec_raw"],
        })

    router_available = registry.has_router()
    available_onnx = sorted(fid for fid in ls.WUWA_FONT_IDS if registry.has_recognizer(fid))
    report: Dict[str, Any] = {
        "pipeline": "route2",
        "lattice_version": ls.LATTICE_SCHEMA_VERSION,
        "image": os.path.abspath(image_path),
        "image_size": [W, H],
        "models": {
            "models_dir": str(registry.models_dir),
            "router_loaded": router_available,
            "onnx_recognizers": available_onnx,
        },
        "timing_ms": {
            "total": round(total_ms, 2),
            "detect": round(t_detect, 2),
            "rectify": round(t_rectify, 2),
            "ui_filter": round(t_ui_filter, 2),
            "route": round(t_route, 2),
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
            "micro_text_mode": micro_text_mode,
            "split_paragraphs": split_paragraphs,
            "paragraph_rows": [
                {"bbox": r1.quad_to_bbox(it["quad"], W, H), "quad": it["quad"].tolist()}
                for it in paragraph_rows
            ],
            "micro_text_triggered": micro_text_triggered,
        },
        "overall_status": overall_status,
        "text": full_text,
        "lines": lines_json,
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
def print_route2_summary(report: Dict[str, Any], out_dir: str):
    det = report["detection"]
    tm = report["timing_ms"]
    print(
        "[Route2] status=%s | lines=%d | boxes=%d (ui_filtered=%d, cands=%d, fallback=%s) | %.0fms"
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
        description="WuWaFontOCR Route 2 (RapidOCR Detect + Rectify + ONNX Router & Specialist CTC)"
    )
    sub = parser.add_subparsers(dest="cmd")

    p_dec = sub.add_parser("decode", help="Detect, rectify, route, and decode WuWa fonts via ONNX")
    p_dec.add_argument("image", help="Input image path")
    p_dec.add_argument("--out", default=None, help="Output directory")
    p_dec.add_argument(
        "--models-dir",
        default=str(DEFAULT_MODELS_DIR),
        help="Directory containing models_manifest.json, font_cls.onnx, and rec_<font>.onnx",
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
        help="Document-level soft font voting across >=2 strips when --font auto (default: auto)",
    )
    p_dec.add_argument(
        "--detect",
        choices=["auto", "ocr", "none"],
        default="auto",
        help="Detection mode: auto (RapidOCR + fallback), ocr (RapidOCR only), none (whole image)",
    )
    p_dec.add_argument(
        "--filter-ui",
        choices=["auto", "off"],
        default="auto",
        help="Conservative normal-UI text filter + router UI gate (default: auto)",
    )
    p_dec.add_argument(
        "--micro-text",
        choices=["auto", "on", "off"],
        default="auto",
        help="Multi-scale 2x tiled micro-text rescue: auto (only if 0 lines kept), on (always), off (default: auto)",
    )
    p_dec.add_argument(
        "--split-paragraphs",
        choices=["auto", "on", "off"],
        default="auto",
        help="Split clear horizontal text rows before CTC (on allows shorter rows, off disables splitting)",
    )
    p_dec.add_argument(
        "--save-debug",
        action="store_true",
        help="Save rectified candidate crops and dropped_boxes.json under <out>/debug/",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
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
    report = decode_route2(
        image_path=args.image,
        out_dir=out_dir,
        models_dir=args.models_dir,
        detect_mode=args.detect,
        filter_ui_mode=args.filter_ui,
        font=args.font,
        font_vote_mode=args.font_vote,
        micro_text_mode=args.micro_text,
        split_paragraphs=args.split_paragraphs,
        save_debug=args.save_debug,
    )
    print_route2_summary(report, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
