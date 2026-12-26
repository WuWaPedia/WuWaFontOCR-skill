"""Deterministic vocabularies, canonical preprocessing, and calibrated CTC decoding.

Zero PyTorch dependency: runs cleanly in lightweight Python environments (numpy + Pillow).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

FONT_IDS: Tuple[str, ...] = (
    "solaris",
    "ragunna",
    "septimont",
    "lahai-roi",
    "federation",
    "digitaltube",
    "oldfont",
)
OOD_CLASSES: Tuple[str, ...] = ("normal_ui", "pseudo_ood")
ROUTER_CLASSES: Tuple[str, ...] = FONT_IDS + OOD_CLASSES
ROUTER_CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(ROUTER_CLASSES)}
ROUTER_IDX_TO_CLASS: Dict[int, str] = {i: name for i, name in enumerate(ROUTER_CLASSES)}

BLANK_TOKEN = "<blank>"
SPACE_TOKEN = " "
BLANK_ID = 0
SPACE_ID = 1

DEFAULT_ROUTER_HEIGHT = 48
DEFAULT_ROUTER_WIDTH = 256
DEFAULT_REC_HEIGHT = 48
DEFAULT_REC_MIN_WIDTH = 64
DEFAULT_REC_MAX_WIDTH = 512
DEFAULT_REC_STRIDE = 4


def default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_assets_dir() -> Path:
    root = default_project_root()
    direct = root / "assets"
    if (direct / "fonts.json").exists():
        return direct
    return root / "upstream" / "assets"


def default_fonts_json() -> Path:
    return default_assets_dir() / "fonts.json"


def default_fonts_dir() -> Path:
    return default_assets_dir() / "fonts"


@dataclass(frozen=True)
class FontVocab:
    """Deterministic per-font CTC vocabulary.

    Token IDs:
      0 -> '<blank>'
      1 -> ' ' (space)
      2.. -> exact canon_chars in upstream/assets/fonts.json order
    """

    font_id: str
    name: str
    en: str
    ttf_file: str
    canon_chars: str
    tokens: Tuple[str, ...]
    char_to_id: Dict[str, int]
    overrides: Dict[str, str]
    exclude: Tuple[str, ...]
    variants: Dict[str, str]

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def blank_id(self) -> int:
        return BLANK_ID

    @property
    def space_id(self) -> int:
        return SPACE_ID

    @classmethod
    def from_font_entry(cls, entry: dict) -> "FontVocab":
        canon = str(entry["canon_chars"])
        # Verify uniqueness and absence of space/blank collisions
        seen = set()
        for ch in canon:
            if ch == SPACE_TOKEN:
                raise ValueError(f"Space token must not be in canon_chars for {entry['id']}")
            if ch in seen:
                raise ValueError(f"Duplicate char {ch!r} in canon_chars for {entry['id']}")
            seen.add(ch)
        tokens = (BLANK_TOKEN, SPACE_TOKEN) + tuple(canon)
        char_to_id = {tok: idx for idx, tok in enumerate(tokens)}
        return cls(
            font_id=str(entry["id"]),
            name=str(entry.get("name", "")),
            en=str(entry.get("en", "")),
            ttf_file=str(entry["file"]),
            canon_chars=canon,
            tokens=tokens,
            char_to_id=char_to_id,
            overrides=dict(entry.get("overrides", {})),
            exclude=tuple(entry.get("exclude", ())),
            variants=dict(entry.get("variants", {})),
        )

    def normalize_text(self, text: str, strict: bool = False) -> str:
        """Map variant glyphs & case to canonical font vocabulary."""
        out: List[str] = []
        prev_space = True  # strips leading spaces
        for raw_ch in text:
            ch = self.overrides.get(raw_ch, raw_ch)
            if "a" <= ch <= "z":
                ch = ch.upper()
                ch = self.overrides.get(ch, ch)
            if ch.isspace():
                if not prev_space:
                    out.append(SPACE_TOKEN)
                    prev_space = True
                continue
            if ch in self.char_to_id and self.char_to_id[ch] != BLANK_ID:
                out.append(ch)
                prev_space = False
            elif strict:
                raise ValueError(
                    f"Character {raw_ch!r} (mapped {ch!r}) is not in {self.font_id} canon_chars"
                )
        if out and out[-1] == SPACE_TOKEN:
            out.pop()
        return "".join(out)

    def encode(self, text: str, strict: bool = False) -> List[int]:
        norm = self.normalize_text(text, strict=strict)
        return [self.char_to_id[ch] for ch in norm]

    def decode_ids(self, ids: Sequence[int]) -> str:
        chars: List[str] = []
        for idx in ids:
            i = int(idx)
            if i <= BLANK_ID or i >= len(self.tokens):
                continue
            chars.append(self.tokens[i])
        return "".join(chars)

    def to_manifest_dict(self) -> dict:
        return {
            "font_id": self.font_id,
            "name": self.name,
            "en": self.en,
            "ttf_file": self.ttf_file,
            "canon_chars": self.canon_chars,
            "vocab_size": self.vocab_size,
            "tokens": list(self.tokens),
            "blank_id": BLANK_ID,
            "space_id": SPACE_ID,
            "overrides": dict(self.overrides),
            "exclude": list(self.exclude),
            "variants": dict(self.variants),
        }

    @classmethod
    def from_manifest_dict(cls, data: dict) -> "FontVocab":
        tokens = tuple(data["tokens"])
        char_to_id = {tok: idx for idx, tok in enumerate(tokens)}
        return cls(
            font_id=str(data["font_id"]),
            name=str(data.get("name", "")),
            en=str(data.get("en", "")),
            ttf_file=str(data.get("ttf_file", "")),
            canon_chars=str(data["canon_chars"]),
            tokens=tokens,
            char_to_id=char_to_id,
            overrides=dict(data.get("overrides", {})),
            exclude=tuple(data.get("exclude", ())),
            variants=dict(data.get("variants", {})),
        )


def load_font_vocabs(fonts_json: Optional[Path | str] = None) -> Dict[str, FontVocab]:
    """Load all 7 deterministic FontVocab definitions from upstream/assets/fonts.json."""
    path = Path(fonts_json) if fonts_json is not None else default_fonts_json()
    raw = json.loads(path.read_text(encoding="utf-8"))
    vocabs: Dict[str, FontVocab] = {}
    for entry in raw["fonts"]:
        v = FontVocab.from_font_entry(entry)
        vocabs[v.font_id] = v
    missing = [fid for fid in FONT_IDS if fid not in vocabs]
    if missing:
        raise ValueError(f"Missing expected fonts in {path}: {missing}")
    return {fid: vocabs[fid] for fid in FONT_IDS}


# ---------------------------------------------------------------------------
# Canonical image preprocessing (shared across train / val / export / runtime)
# ---------------------------------------------------------------------------


def _ensure_rgb_uint8(img: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def preprocess_router_image(
    img: np.ndarray | Image.Image,
    target_h: int = DEFAULT_ROUTER_HEIGHT,
    target_w: int = DEFAULT_ROUTER_WIDTH,
    min_h_for_wide: int = 32,
) -> np.ndarray:
    """Aspect-preserving resize + zero-pad (neutral gray in [-1, 1]) to [3, 48, 256].

    Behavior:
      - If width at height=48 fits in 256px: resize to (nw, 48) and right-pad with 0.0.
      - If slightly wider (aspect 5.33..8.0): shrink uniformly down to height >= 32 and
        vertically center-pad with 0.0.
      - If ultra-wide (aspect > 8.0): resize to height=32 and center-crop 256px horizontally
        so glyph geometry stays crisp and undistorted.
    """
    rgb = _ensure_rgb_uint8(img)
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((3, target_h, target_w), dtype=np.float32)

    scale = float(target_h) / float(h)
    if w * scale > target_w:
        scale = max(float(min_h_for_wide) / float(h), float(target_w) / float(w))

    nw = max(1, int(round(w * scale)))
    nh = max(1, min(target_h, int(round(h * scale))))

    pil_resized = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_resized, dtype=np.float32) / 127.5 - 1.0  # [nh, nw, 3] in [-1, 1]

    if nw > target_w:
        x0 = (nw - target_w) // 2
        arr = arr[:, x0 : x0 + target_w, :]
        nw = target_w

    canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, :nw, :] = arr
    return np.transpose(canvas, (2, 0, 1)).copy()


def preprocess_rec_image(
    img: np.ndarray | Image.Image,
    target_h: int = DEFAULT_REC_HEIGHT,
    min_w: int = DEFAULT_REC_MIN_WIDTH,
    max_w: Optional[int] = DEFAULT_REC_MAX_WIDTH,
    align: int = DEFAULT_REC_STRIDE,
) -> Tuple[np.ndarray, int]:
    """Fixed-height (48px) dynamic-width preprocessing -> ([3, 48, W_pad], valid_w).

    - Aspect-preserving resize to height 48.
    - If max_w is provided and resized width exceeds max_w, downscales width to max_w
      (set max_w=None at inference to support arbitrarily wide lines!).
    - Right-pads with 0.0 (neutral in [-1, 1]) to next multiple of `align` (min `min_w`).
    Returns (tensor_chw_float32, valid_w_px).
    """
    rgb = _ensure_rgb_uint8(img)
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        w_pad = max(align, ((min_w + align - 1) // align) * align)
        return np.zeros((3, target_h, w_pad), dtype=np.float32), align

    scale = float(target_h) / float(h)
    nw = max(align, int(round(w * scale)))
    if max_w is not None and nw > max_w:
        nw = max_w

    w_pad = max(min_w, ((nw + align - 1) // align) * align)
    pil_resized = Image.fromarray(rgb).resize((nw, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_resized, dtype=np.float32) / 127.5 - 1.0  # [48, nw, 3]

    canvas = np.zeros((target_h, w_pad, 3), dtype=np.float32)
    canvas[:, :nw, :] = arr
    return np.transpose(canvas, (2, 0, 1)).copy(), nw


# ---------------------------------------------------------------------------
# Calibrated CTC greedy decoder with per-character Top-K & x_span localization
# ---------------------------------------------------------------------------


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax along the last axis with temperature scaling."""
    temp = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    return probs.astype(np.float32)


@dataclass
class DecodedChar:
    char: str
    token_id: int
    prob: float
    mean_prob: float
    blank_prob: float
    frame_start: int
    frame_end: int
    peak_frame: int
    x_span: Tuple[float, float]
    x_span_px: Tuple[int, int]
    topk: List[Tuple[str, float]]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["x_span"] = [round(self.x_span[0], 4), round(self.x_span[1], 4)]
        d["x_span_px"] = [int(self.x_span_px[0]), int(self.x_span_px[1])]
        d["topk"] = [[c, round(float(p), 5)] for c, p in self.topk]
        d["prob"] = round(float(self.prob), 5)
        d["mean_prob"] = round(float(self.mean_prob), 5)
        d["blank_prob"] = round(float(self.blank_prob), 5)
        return d


@dataclass
class CTCDecodeResult:
    text: str
    raw_text: str
    chars: List[DecodedChar]
    confidence: float
    mean_char_prob: float
    min_char_prob: float
    num_frames: int
    temperature: float

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "confidence": round(float(self.confidence), 5),
            "mean_char_prob": round(float(self.mean_char_prob), 5),
            "min_char_prob": round(float(self.min_char_prob), 5),
            "num_frames": int(self.num_frames),
            "temperature": float(self.temperature),
            "chars": [c.to_dict() for c in self.chars],
        }


def decode_ctc_greedy(
    logits: np.ndarray,
    vocab: FontVocab,
    temperature: float = 1.0,
    top_k: int = 3,
    stride: int = DEFAULT_REC_STRIDE,
    valid_frames: Optional[int] = None,
    strip_edge_spaces: bool = True,
) -> CTCDecodeResult:
    """Decode single-line CTC logits [T, V] into text + per-char Top-K + x_span.

    - Applies temperature-scaled softmax `softmax(logits / temperature)`.
    - Collapses consecutive identical token runs and removes `<blank>` (id=0).
    - For each emitted character run `[frame_start, frame_end)`:
        * `peak_frame`: argmax frame within the run for that token's probability.
        * `prob`: calibrated probability of the chosen token at `peak_frame`.
        * `x_span`: normalized `[frame_start / T, frame_end / T]` in `[0, 1]`.
        * `x_span_px`: `[frame_start * stride, frame_end * stride]` in 48px-height strip pixels.
        * `topk`: Top-K non-blank character candidates `(char, prob)` at `peak_frame`.
    """
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D logits [T, V], got shape {arr.shape}")
    if arr.shape[1] != vocab.vocab_size:
        raise ValueError(
            f"Logits vocab dim {arr.shape[1]} != {vocab.font_id} vocab_size {vocab.vocab_size}"
        )

    total_t = arr.shape[0]
    if valid_frames is not None:
        total_t = max(1, min(total_t, int(valid_frames)))
        arr = arr[:total_t]

    probs = softmax_with_temperature(arr, temperature=temperature)  # [T, V]
    best_ids = np.argmax(probs, axis=-1)  # [T]
    k_eff = max(1, min(int(top_k), vocab.vocab_size - 1))

    chars: List[DecodedChar] = []
    t = 0
    while t < total_t:
        tid = int(best_ids[t])
        t_end = t + 1
        while t_end < total_t and int(best_ids[t_end]) == tid:
            t_end += 1

        if tid != BLANK_ID:
            run_probs = probs[t:t_end, tid]
            rel_peak = int(np.argmax(run_probs))
            peak_frame = t + rel_peak
            peak_prob = float(run_probs[rel_peak])
            mean_prob = float(np.mean(run_probs))
            blank_prob = float(probs[peak_frame, BLANK_ID])

            # Top-K among all non-blank tokens (ids 1..V-1) at peak_frame
            non_blank_probs = probs[peak_frame, 1:]
            top_rel = np.argsort(-non_blank_probs)[:k_eff]
            topk_list = [
                (vocab.tokens[int(idx) + 1], float(non_blank_probs[int(idx)]))
                for idx in top_rel
            ]

            chars.append(
                DecodedChar(
                    char=vocab.tokens[tid],
                    token_id=tid,
                    prob=peak_prob,
                    mean_prob=mean_prob,
                    blank_prob=blank_prob,
                    frame_start=t,
                    frame_end=t_end,
                    peak_frame=peak_frame,
                    x_span=(float(t) / float(total_t), float(t_end) / float(total_t)),
                    x_span_px=(int(t * stride), int(t_end * stride)),
                    topk=topk_list,
                )
            )
        t = t_end

    raw_text = "".join(c.char for c in chars)

    if strip_edge_spaces:
        start_i = 0
        end_i = len(chars)
        while start_i < end_i and chars[start_i].char == SPACE_TOKEN:
            start_i += 1
        while end_i > start_i and chars[end_i - 1].char == SPACE_TOKEN:
            end_i -= 1
        chars = chars[start_i:end_i]

    # Collapse consecutive spaces cleanly in output text while keeping char spans aligned
    collapsed_chars: List[DecodedChar] = []
    for c in chars:
        if c.char == SPACE_TOKEN and collapsed_chars and collapsed_chars[-1].char == SPACE_TOKEN:
            continue
        collapsed_chars.append(c)
    chars = collapsed_chars

    text = "".join(c.char for c in chars)
    non_space_probs = [c.prob for c in chars if c.char != SPACE_TOKEN]
    if non_space_probs:
        log_sum = sum(math.log(max(p, 1e-7)) for p in non_space_probs)
        geo_conf = math.exp(log_sum / len(non_space_probs))
        mean_conf = float(np.mean(non_space_probs))
        min_conf = float(np.min(non_space_probs))
    else:
        geo_conf = 0.0
        mean_conf = 0.0
        min_conf = 0.0

    return CTCDecodeResult(
        text=text,
        raw_text=raw_text,
        chars=chars,
        confidence=geo_conf,
        mean_char_prob=mean_conf,
        min_char_prob=min_conf,
        num_frames=total_t,
        temperature=float(temperature),
    )


def decode_ctc_batch(
    logits_batch: np.ndarray,
    vocab: FontVocab,
    temperature: float = 1.0,
    top_k: int = 3,
    stride: int = DEFAULT_REC_STRIDE,
    valid_frames_list: Optional[Sequence[int]] = None,
) -> List[CTCDecodeResult]:
    arr = np.asarray(logits_batch, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D logits [B, T, V], got shape {arr.shape}")
    results: List[CTCDecodeResult] = []
    for i in range(arr.shape[0]):
        vf = int(valid_frames_list[i]) if valid_frames_list is not None else None
        results.append(
            decode_ctc_greedy(
                arr[i],
                vocab=vocab,
                temperature=temperature,
                top_k=top_k,
                stride=stride,
                valid_frames=vf,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Edit distance, CER, and character alignment (for metrics & CTC calibration)
# ---------------------------------------------------------------------------


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    curr = [0] * (lb + 1)
    for i in range(1, la + 1):
        curr[0] = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[lb]


def compute_cer(pred: str, target: str) -> Tuple[int, int, float]:
    """Return (edit_distance, ref_len, cer)."""
    dist = levenshtein_distance(pred, target)
    ref_len = max(1, len(target))
    return dist, len(target), float(dist) / float(ref_len)


def align_pred_to_target(pred: str, target: str) -> List[bool]:
    """Align predicted chars to target chars via Levenshtein DP.

    Returns a boolean list of length len(pred) where True means pred[i] matched
    a corresponding identical target character in an optimal edit alignment.
    Used for exact per-character confidence calibration (ECE / Temperature Scaling).
    """
    n, m = len(pred), len(target)
    if n == 0:
        return []
    if m == 0:
        return [False] * n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        pi = pred[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for j in range(1, m + 1):
            cost = 0 if pi == target[j - 1] else 1
            row_cur[j] = min(row_prev[j] + 1, row_cur[j - 1] + 1, row_prev[j - 1] + cost)

    matched = [False] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and pred[i - 1] == target[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            matched[i - 1] = True
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            matched[i - 1] = False
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            matched[i - 1] = False
            i -= 1
        else:
            j -= 1
    return matched
