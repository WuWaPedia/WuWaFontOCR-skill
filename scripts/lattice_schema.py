#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Character Lattice JSON Schema & Probability Calibration Utilities.

Shared contract across Route 1 (RapidOCR + template matching), upcoming
Route 2 (ONNX recognition), and standalone Wiki web components.
Intentionally uses Python stdlib only (no cv2/numpy/onnxruntime dependencies).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

LATTICE_SCHEMA_VERSION = "1.0"

WUWA_FONT_IDS: Tuple[str, ...] = (
    "solaris",
    "ragunna",
    "septimont",
    "lahai-roi",
    "federation",
    "digitaltube",
    "oldfont",
)
OOD_FONT_KEY = "pseudo_ood"

# Default calibration hyperparameters
DEFAULT_CHAR_TEMP = 0.055
DEFAULT_FONT_TEMP = 0.045
DEFAULT_AMBIG_PROB_THRESH = 0.85


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def calibrate_cell_candidates(
    candidates: Sequence[Dict[str, Any]],
    temperature: float = DEFAULT_CHAR_TEMP,
    top_k: int = 3,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Convert raw template Dice scores (`candidates`) into calibrated probabilities.

    Key safety property:
      Uses an absolute Dice confidence gate `abs_gate = clamp((top_score - 0.55) / 0.35, 0.0, 1.0)`
      scaling the temperature-softmax mass so a low-Dice FAIL cell (e.g. top=0.55, 2nd=0.45)
      NEVER reports an inflated probability like 0.95; residual probability mass `(1 - abs_gate)`
      implicitly belongs to unknown/OOD.

    Deduplicates multiple shape variants of the same canonical character (e.g. Ragunna H/H[H2]),
    retaining the highest score per unique character.
    """
    if not candidates:
        return 0.0, []

    # Deduplicate by canonical character (preserving descending score order)
    best_by_ch: Dict[str, float] = {}
    ordered_unique: List[Tuple[str, float]] = []
    for cd in candidates:
        ch = cd.get("ch") if "ch" in cd else cd.get("char")
        if ch is None:
            continue
        ch_s = str(ch)
        sc = float(cd.get("score", 0.0))
        if ch_s not in best_by_ch:
            best_by_ch[ch_s] = sc
            ordered_unique.append((ch_s, sc))
        elif sc > best_by_ch[ch_s]:
            best_by_ch[ch_s] = sc
            ordered_unique = [(c, best_by_ch[c]) for c, _ in ordered_unique]

    if not ordered_unique:
        return 0.0, []

    ordered_unique.sort(key=lambda kv: -kv[1])
    top_score = ordered_unique[0][1]
    abs_gate = _clamp((top_score - 0.55) / 0.35, 0.0, 1.0)

    temp = max(1e-4, float(temperature))
    # Use up to top 6 unique candidates for stable softmax normalization
    pool = ordered_unique[: max(6, top_k)]
    exps = [math.exp((sc - top_score) / temp) for _, sc in pool]
    denom = sum(exps) or 1.0

    top_list: List[Dict[str, Any]] = []
    for (ch_s, _sc), ex in zip(pool[:top_k], exps[:top_k]):
        p = abs_gate * (ex / denom)
        top_list.append({"ch": ch_s, "prob": round(p, 4)})

    top1_prob = top_list[0]["prob"] if top_list else 0.0
    return top1_prob, top_list


def calibrate_line_fonts_and_wuwa_prob(
    font_scores: Dict[str, float],
    selected_font: str,
    font_margin: Optional[float],
    cell_scores: Sequence[float],
    cell_statuses: Sequence[str],
    forced_font: Optional[str] = None,
    font_temp: float = DEFAULT_FONT_TEMP,
) -> Tuple[Dict[str, float], float]:
    """
    Estimate:
      1) `wuwa_prob` in [0.0, 1.0]: probability this line is genuine mapped WuWa script
         (vs noise / normal UI / unmapped pseudo-script).
      2) `font_probs`: calibrated distribution over the 7 WuWa fonts + `"pseudo_ood"`,
         summing to ~1.0.
    """
    n = len(cell_scores)
    mean_sc = (sum(cell_scores) / float(n)) if n > 0 else 0.0
    ok_cnt = sum(1 for st in cell_statuses if st == "OK")
    nf_cnt = sum(1 for st in cell_statuses if st != "FAIL")
    ok_ratio = ok_cnt / float(max(1, n))
    nf_ratio = nf_cnt / float(max(1, n))

    # 1) Absolute Dice quality ramp
    s_score = _clamp((mean_sc - 0.55) / 0.32, 0.0, 1.0)

    # 2) Inter-font discriminability ramp + cell coverage
    cov = 0.65 * nf_ratio + 0.35 * ok_ratio
    len_factor = _clamp(n / 4.0, 0.45, 1.0)
    if forced_font:
        # Without inter-font margin signal, rely purely on absolute Dice + status coverage
        # so forced_font never inflates wuwa_prob on low-score clutter boxes.
        wuwa_prob = (0.75 * s_score + 0.25 * cov) * (0.80 + 0.20 * len_factor)
    else:
        fm = float(font_margin) if font_margin is not None else 0.0
        s_margin = _clamp(fm / 0.08, 0.0, 1.0)
        wuwa_prob = (0.62 * s_score + 0.20 * s_margin + 0.18 * cov) * (0.80 + 0.20 * len_factor)

    # Extra caution on very short lines with zero OK cells (common in pseudo-script noise)
    if n <= 3 and ok_cnt == 0 and not forced_font:
        wuwa_prob *= 0.78

    wuwa_prob = round(_clamp(wuwa_prob, 0.0, 1.0), 4)

    # Calibrated font distribution
    if forced_font:
        font_probs: Dict[str, float] = {
            fid: (1.0 if fid == forced_font else 0.0) for fid in WUWA_FONT_IDS
        }
        font_probs[OOD_FONT_KEY] = 0.0
        return font_probs, wuwa_prob

    scores_vec = [(fid, float(font_scores.get(fid, 0.0))) for fid in WUWA_FONT_IDS]
    max_fs = max((sc for _, sc in scores_vec), default=0.0)
    temp = max(1e-4, float(font_temp))
    exps = [math.exp((sc - max_fs) / temp) for _, sc in scores_vec]
    denom = sum(exps) or 1.0

    font_probs = {}
    assigned = 0.0
    for (fid, _), ex in zip(scores_vec, exps):
        p = round(wuwa_prob * (ex / denom), 4)
        font_probs[fid] = p
        assigned += p

    # Ensure selected font never rounds below 0 and pseudo_ood absorbs residual cleanly
    ood_prob = round(_clamp(1.0 - assigned, 0.0, 1.0), 4)
    font_probs[OOD_FONT_KEY] = ood_prob
    return font_probs, wuwa_prob


def build_char_lattice(
    cells_json: Sequence[Dict[str, Any]],
    temperature: float = DEFAULT_CHAR_TEMP,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Build the canonical `chars` list from serialized cell dicts (each containing
    `index`, `bbox`, `char`, `label`, `status`, and `candidates`).
    """
    chars: List[Dict[str, Any]] = []
    for cell in cells_json:
        bbox = cell.get("bbox") or [0, 0, 0, 0]
        x0 = int(bbox[0])
        x1 = int(bbox[0] + max(0, int(bbox[2]) - 1))
        cands = cell.get("candidates") or []
        prob, top3 = calibrate_cell_candidates(cands, temperature=temperature, top_k=top_k)

        ch = cell.get("char")
        label = cell.get("label")
        if ch is None:
            ch = top3[0]["ch"] if top3 else "?"
        if label is None:
            label = ch

        chars.append({
            "pos": int(cell.get("index", len(chars) + 1)),
            "ch": str(ch),
            "label": str(label),
            "prob": prob,
            "top3": top3,
            "x_span": [x0, x1],
            "bbox": [int(v) for v in bbox],
            "status": str(cell.get("status", "FAIL")),
        })
    return chars


def attach_lattice_fields_to_line(
    line_dict: Dict[str, Any],
    forced_font: Optional[str] = None,
    char_temp: float = DEFAULT_CHAR_TEMP,
    font_temp: float = DEFAULT_FONT_TEMP,
) -> Dict[str, Any]:
    """
    Enrich a Route 1/Route 2 line dict in-place (and return it) with canonical
    Character Lattice fields: `font_probs`, `wuwa_prob`, `raw_text`, and `chars`.
    Preserves 100% of existing keys.
    """
    cells = line_dict.get("cells") or []
    chars = build_char_lattice(cells, temperature=char_temp, top_k=3)
    cell_scores = [float(c.get("score", 0.0)) for c in cells]
    cell_statuses = [str(c.get("status", "FAIL")) for c in cells]

    font_probs, wuwa_prob = calibrate_line_fonts_and_wuwa_prob(
        font_scores=line_dict.get("font_scores") or {},
        selected_font=str(line_dict.get("font") or ""),
        font_margin=line_dict.get("font_margin"),
        cell_scores=cell_scores,
        cell_statuses=cell_statuses,
        forced_font=forced_font,
        font_temp=font_temp,
    )

    line_dict["font_probs"] = font_probs
    line_dict["wuwa_prob"] = wuwa_prob
    line_dict["raw_text"] = str(line_dict.get("text") or "")
    line_dict["chars"] = chars
    return line_dict


def format_lattice_for_agent(
    report: Dict[str, Any],
    prob_thresh: float = DEFAULT_AMBIG_PROB_THRESH,
    max_ambig_per_line: int = 12,
) -> str:
    """
    Render a compact, token-efficient summary of a report's Character Lattice for Agent stdout.
    - Always shows per-line font, `wuwa_prob`, status, and `raw_text`.
    - Only expands low-confidence / non-OK positions (`prob < prob_thresh` or `status != "OK"`)
      inline as `pos4:[G:0.54/J:0.41/I:0.03]` so clean OK lines remain single-line and tiny.
    """
    lines = report.get("lines") or []
    if not lines:
        return "  (no verified WuWa font lines detected)"

    out_rows: List[str] = []
    for ln in lines:
        ln_num = ln.get("line", 1)
        st = ln.get("status", "FAIL")
        fid = ln.get("font", "?")
        fname = ln.get("font_name", fid)
        fm = ln.get("font_margin")
        fm_s = "locked" if fm is None else ("%.3f" % float(fm))
        wp = float(ln.get("wuwa_prob", 0.0))
        prep = ln.get("prep_used", "-")
        raw_text = ln.get("raw_text", ln.get("text", ""))

        out_rows.append(
            "  L%d [%s] %s (%s, wuwa_prob=%.2f, fm=%s, %s): %s"
            % (ln_num, st, fname, fid, wp, fm_s, prep, raw_text)
        )

        chars = ln.get("chars") or []
        ambig_tokens: List[str] = []
        for ch_item in chars:
            p = float(ch_item.get("prob", 0.0))
            cst = ch_item.get("status", "FAIL")
            if p < prob_thresh or cst != "OK":
                top3 = ch_item.get("top3") or []
                if top3:
                    opts = "/".join("%s:%.2f" % (o["ch"], float(o["prob"])) for o in top3[:3])
                else:
                    opts = "%s:%.2f" % (ch_item.get("ch", "?"), p)
                ambig_tokens.append("pos%d:[%s]" % (int(ch_item.get("pos", 0)), opts))

        if ambig_tokens:
            shown = ambig_tokens[:max_ambig_per_line]
            tail = (
                " ... (+%d more in report.json)" % (len(ambig_tokens) - max_ambig_per_line)
                if len(ambig_tokens) > max_ambig_per_line
                else ""
            )
            out_rows.append("    ambig: " + " ".join(shown) + tail)

    return "\n".join(out_rows)
