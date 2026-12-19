#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WuWa Font OCR —— 《鸣潮》字体系统识别与现实文字转换工具

对照表与转换规则来源：
  《鸣潮百科》灰机wiki（https://wuwa.huijiwiki.com/）
    - 文字对照表：https://wuwa.huijiwiki.com/p/830
    - 文字转换器：https://wuwa.huijiwiki.com/p/13817
    - 备用转换器：https://wuwapedia.github.io/WuWaFontConverter/
    - 字体考据分类：https://wuwa.huijiwiki.com/p/1382
 字体文件：用户提供的《鸣潮字体包》（D:\\DOWN\\鸣潮字体包.zip，与《鸣潮百科》文字转换器同源字体）。

本 skill 仓库：https://github.com/WuWaPedia/WuWaFontOCR-skill
  WuWaFontOCR-skill 是 WuWaFontConverter 的姊妹项目（同为《鸣潮百科》协作组作品）。

支持双向转换：
  - decode（识别 / 逆向）：鸣潮字形（截图） → 现实文字。字体把「现实文字」映射为「鸣潮字形」，
    本工具对每个字形做归一化模板匹配，反查其现实文字。
  - encode（生成 / 正向）：现实文字 → 鸣潮字形，用字体直接渲染为 PNG / 纯矢量路径 SVG。
  - 多字体自动判别 + 逐字候选 + 置信度/差距 + 回读校验图，供 AI 视觉复核，避免误判。

用法：
  python wuwa_font.py info
  python wuwa_font.py reference [--out DIR]
  python wuwa_font.py slice IMAGE [--out DIR] [--mode auto|grid] [--cols N --rows M]
  python wuwa_font.py decode IMAGE [--out DIR] [--font auto|ID] [--roi x,y,w,h ...]
                               [--boxes "x,y,w,h;..."] [--topk N] [--prep flat|adaptive]
  python wuwa_font.py verify IMAGE --font ID --text "TEXT" [--roi x,y,w,h]
  python wuwa_font.py encode "TEXT" --font ID [--format png|svg|both] [--out PATH]
                               [--size 72] [--fg #ffffff] [--bg #141821|transparent]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None

# ----------------------------------------------------------------------------
# 路径与常量
# ----------------------------------------------------------------------------
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPTS_DIR)
ASSETS_DIR = os.path.join(SKILL_DIR, "assets")
FONT_DIR = os.path.join(ASSETS_DIR, "fonts")
META_PATH = os.path.join(ASSETS_DIR, "fonts.json")
CACHE_DIR = os.path.join(ASSETS_DIR, "_cache")
REF_DIR = os.path.join(ASSETS_DIR, "reference")

TEMPLATE_VERSION = 7
S = 112          # 归一化画布边长
PAD = 8          # 归一化留白
MIN_SCORE = 0.72     # 低于此分判 FAIL
OK_SCORE = 0.84      # 高于等于此分才可能判 OK
OK_MARGIN = 0.035    # 与同字体第二候选（不同字符）的分差下限

ATTRIBUTION = ("对照表与转换规则来源：《鸣潮百科》灰机wiki（https://wuwa.huijiwiki.com/）"
               "「文字对照表」https://wuwa.huijiwiki.com/p/830 、"
               "「文字转换器」https://wuwa.huijiwiki.com/p/13817")

STATUS_RANK = {"OK": 0, "CHECK": 1, "FAIL": 2}

CJK_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyh.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def cjk_font(size: int):
    for p in CJK_FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def load_meta():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_font_defs(meta):
    return meta["fonts"]


def find_font(meta, fid):
    for f in meta["fonts"]:
        if f["id"] == fid:
            return f
    raise KeyError("未知字体 id: %s（可选：%s）" % (fid, ", ".join(f["id"] for f in meta["fonts"])))


# ----------------------------------------------------------------------------
# 模板构建与缓存
# ----------------------------------------------------------------------------
def _render_raw(font_path: str, ch: str, size: int = 260) -> np.ndarray:
    """用字体把输入字符 ch 渲染为灰度浮点图（0..1）。"""
    f = ImageFont.truetype(font_path, size)
    canvas = size * 4
    origin = size + size // 2
    im = Image.new("L", (canvas, canvas), 0)
    ImageDraw.Draw(im).text((origin, origin), ch, font=f, fill=255)
    a = np.asarray(im, np.float32) / 255.0
    # 若贴到画布边缘则扩大画布重试
    if a[0].max() > 0.05 or a[-1].max() > 0.05 or a[:, 0].max() > 0.05 or a[:, -1].max() > 0.05:
        canvas2 = canvas * 2
        origin2 = canvas2 // 2
        im = Image.new("L", (canvas2, canvas2), 0)
        ImageDraw.Draw(im).text((origin2, origin2), ch, font=f, fill=255)
        a = np.asarray(im, np.float32) / 255.0
    return a


def _tight_crop(mask: np.ndarray, thr: float = 0.08):
    ys, xs = np.where(mask > thr)
    if len(ys) == 0:
        return None
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def normalize_mask(mask: np.ndarray, S: int = S, pad: int = PAD) -> np.ndarray:
    """把紧致裁剪的掩码等比缩放并居中到 S×S 画布。"""
    h, w = mask.shape
    target = S - 2 * pad
    s = target / float(max(h, w))
    nw = max(1, int(round(w * s)))
    nh = max(1, int(round(h * s)))
    im = Image.fromarray((mask * 255).clip(0, 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    a = np.asarray(im, np.float32) / 255.0
    out = np.zeros((S, S), np.float32)
    y0 = (S - nh) // 2
    x0 = (S - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = a
    return out


def norm_from_ink(ink_crop: np.ndarray, S: int = S, pad: int = PAD):
    """ink_crop: 浮点墨迹掩码（已裁剪到包含墨迹的矩形）。返回 (norm, aspect)。"""
    h, w = ink_crop.shape
    return normalize_mask(ink_crop, S, pad), float(w) / float(max(1, h))


def build_templates(meta, force: bool = False):
    """从字体文件构建全部规范化字形模板，并缓存到 assets/_cache。"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    npz_path = os.path.join(CACHE_DIR, "templates_v%d.npz" % TEMPLATE_VERSION)
    json_path = os.path.join(CACHE_DIR, "templates_v%d.json" % TEMPLATE_VERSION)
    if not force and os.path.exists(npz_path) and os.path.exists(json_path):
        return _load_templates(npz_path, json_path)

    from fontTools.ttLib import TTFont  # 仅构建时需要
    from fontTools.pens.boundsPen import BoundsPen

    entries = []
    masks = []
    seen = {}
    font_space_adv = {}
    for fdef in meta["fonts"]:
        fid = fdef["id"]
        font_path = os.path.join(FONT_DIR, fdef["file"])
        tt = TTFont(font_path)
        cmap = tt.getBestCmap()
        upm = tt["head"].unitsPerEm
        gs = tt.getGlyphSet()
        raw_chars = [chr(cp) for cp in sorted(cmap.keys()) if chr(cp) not in (" ", "\xa0")]
        raw_set = set(raw_chars)
        exclude = set(fdef.get("exclude", []))
        overrides = fdef.get("overrides", {})
        variants = fdef.get("variants", {})
        keep_case = bool(fdef.get("keep_case", False))
        # 空格前进宽度（em），用于空格判定；字体缺少 space 字形时用经验值 0.30
        sp_adv = 0.30
        try:
            sp_name = cmap.get(32)
            if sp_name is not None:
                sp_adv = float(tt["hmtx"][sp_name][0]) / float(upm) or 0.30
        except Exception:
            pass
        font_space_adv[fid] = float(sp_adv)
        for raw in raw_chars:
            if raw in exclude:
                continue
            if raw in overrides:
                ch = overrides[raw]
            elif (not keep_case) and raw.islower() and raw.upper() in raw_set:
                # 这些字体的小写字母只是大写字形的缩小副本（对应同一现实文字），
                # 常规排版实际使用大写字形，因此小写副本不作为独立模板。
                continue
            else:
                ch = raw
            raw_render = _render_raw(font_path, raw)
            crop = _tight_crop(raw_render)
            if crop is None:
                continue
            norm, aspect = norm_from_ink(crop)
            # 去重：同一字体、同一规范字符、同一字形（低分辨率差异很小）
            key = (fid, ch)
            dup = False
            if key in seen:
                for prev_i in seen[key]:
                    pm = masks[prev_i]
                    d = 2 * float((pm * norm).sum()) / (float((pm * pm).sum() + (norm * norm).sum()) + 1e-9)
                    if d > 0.985:
                        dup = True
                        break
            if dup:
                continue
            variant = variants.get(raw)
            label = ch if not variant else "%s[%s]" % (ch, variant)
            # 几何信息（全部以 em 为单位），用于空格判定与版面分析
            adv = None
            xmin = xmax = h_em = None
            try:
                gname = cmap.get(ord(raw))
                if gname is not None:
                    adv = float(tt["hmtx"][gname][0]) / float(upm)
                    bp = BoundsPen(gs)
                    gs[gname].draw(bp)
                    if bp.bounds is not None:
                        bx0, by0, bx1, by1 = bp.bounds
                        xmin = float(bx0) / upm
                        xmax = float(bx1) / upm
                        h_em = float(by1 - by0) / upm
            except Exception:
                pass
            idx = len(entries)
            entries.append({
                "shape_id": "%s:%s%s" % (fid, raw, ("#" + variant) if variant else ""),
                "font": fid,
                "font_name": fdef["name"],
                "ch": ch,
                "raw": raw,
                "variant": variant,
                "label": label,
                "aspect": float(aspect),
                "adv": adv,
                "xmin": xmin,
                "xmax": xmax,
                "h_em": h_em,
                "space_adv": float(sp_adv),
                "in_wiki_table": raw not in set(fdef.get("font_only_chars", "")),
            })
            masks.append(norm)
            seen.setdefault(key, []).append(idx)
    arr = np.stack(masks).astype(np.float16)
    np.savez_compressed(npz_path, masks=arr)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"version": TEMPLATE_VERSION, "S": S, "pad": PAD, "entries": entries}, f, ensure_ascii=False, indent=1)
    return _load_templates(npz_path, json_path)


def _load_templates(npz_path, json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    arr = np.load(npz_path)["masks"].astype(np.float32)
    entries = info["entries"]
    if arr.shape[0] != len(entries):
        raise RuntimeError("模板缓存损坏，请运行：python wuwa_font.py --rebuild-templates")
    return entries, arr


def render_template_png(entry, mask, out_size=128):
    """把模板掩码转成白底黑字的 PIL 图，用于对照/复核拼图。"""
    arr = (mask * 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(255 - arr).resize((out_size, out_size), Image.BILINEAR)
    return im.convert("RGB")


# ----------------------------------------------------------------------------
# 匹配器
# ----------------------------------------------------------------------------
class Matcher:
    def __init__(self, entries, masks):
        self.entries = entries
        self.masks = masks                         # (T, S, S) float32
        self.T = masks.shape[0]
        self.flat = masks.reshape(self.T, -1)
        self.norm2 = (self.flat ** 2).sum(axis=1)
        self.font_idx = {}
        for i, e in enumerate(entries):
            self.font_idx.setdefault(e["font"], []).append(i)
        self.font_idx = {k: np.array(v) for k, v in self.font_idx.items()}
        self.font_flat = {k: np.ascontiguousarray(self.flat[v]) for k, v in self.font_idx.items()}
        self.font_norm2 = {k: self.norm2[v] for k, v in self.font_idx.items()}
        self._shift_cache = {}

    # ---- 粗匹配：零位移软 Dice，一次矩阵乘法 ----
    def coarse_all(self, qnorm):
        qf = qnorm.reshape(-1)
        q2 = float((qf ** 2).sum())
        dots = self.flat @ qf
        return 2.0 * dots / (self.norm2 + q2 + 1e-9)

    # ---- 精匹配：小范围平移搜索 ----
    def fine_one(self, qnorm, idx, shift=2):
        q2 = float((qnorm ** 2).sum())
        m = self.masks[idx]
        key = (idx, shift)
        shifts = self._shift_cache.get(key)
        if shifts is None:
            lst = []
            for dy in range(-shift, shift + 1):
                for dx in range(-shift, shift + 1):
                    lst.append(np.roll(np.roll(m, dy, axis=0), dx, axis=1))
            shifts = np.stack(lst)             # (L, S, S)
            self._shift_cache[key] = shifts
        dots = np.tensordot(shifts, qnorm, axes=([1, 2], [0, 1]))
        dices = 2.0 * dots / (q2 + self.norm2[idx] + 1e-9)
        return float(dices.max())

    def aspect_penalty(self, q_aspect, t_aspect):
        ratio = max(1e-3, q_aspect) / max(1e-3, t_aspect)
        lr = abs(math.log(ratio))
        if lr <= 0.16:
            return 0.0
        return min(0.12, (lr - 0.16) * 0.30)

    def candidates(self, qnorm, q_aspect, font=None, topk=5, shift=2, per_font_keep=2):
        """返回排序后的候选列表。font=None 时在全部字体中匹配并保证每个字体至少参与精匹配。"""
        coarse = self.coarse_all(qnorm)
        if font is not None:
            allowed = self.font_idx[font]
            native = allowed
        else:
            allowed = np.arange(self.T)
            native = None
        order = allowed[np.argsort(-coarse[allowed])]
        short = list(order[:max(14, topk * 2)])
        if font is None:
            for fid, idxs in self.font_idx.items():
                top_local = idxs[np.argsort(-coarse[idxs])[:per_font_keep]]
                for i in top_local:
                    if int(i) not in short:
                        short.append(int(i))
        cands = []
        for idx in short:
            idx = int(idx)
            e = self.entries[idx]
            if native is not None and idx not in native:
                continue
            fine = self.fine_one(qnorm, idx, shift=shift)
            pen = self.aspect_penalty(q_aspect, e["aspect"])
            cands.append({
                "shape_id": e["shape_id"],
                "font": e["font"],
                "font_name": e["font_name"],
                "ch": e["ch"],
                "raw": e["raw"],
                "variant": e["variant"],
                "label": e["label"],
                "dice": round(fine, 5),
                "score": round(fine - pen, 5),
                "pen": round(pen, 4),
                "idx": idx,
            })
        cands.sort(key=lambda c: (-c["score"], -c["dice"]))
        return cands

    def best_single(self, qnorm, q_aspect, font=None):
        cands = self.candidates(qnorm, q_aspect, font=font, topk=1, shift=2)
        return cands[0] if cands else None

    def coarse_best(self, qnorm, q_aspect, font=None):
        """仅用零位移粗匹配（快，用于分割阶段 DP/合并判定）。返回 (调整后分数, idx, 原始dice, 惩罚)。"""
        qf = qnorm.reshape(-1)
        q2 = float((qf ** 2).sum())
        if font is None:
            dots = self.flat @ qf
            norms = self.norm2
            i = int(np.argmax(dots / (norms + q2 + 1e-9)))
            raw = float(2.0 * dots[i] / (norms[i] + q2 + 1e-9))
        else:
            dots = self.font_flat[font] @ qf
            norms = self.font_norm2[font]
            k = int(np.argmax(dots / (norms + q2 + 1e-9)))
            i = int(self.font_idx[font][k])
            raw = float(2.0 * dots[k] / (norms[k] + q2 + 1e-9))
        e = self.entries[i]
        pen = self.aspect_penalty(q_aspect, e["aspect"])
        return raw - pen, i, raw, pen


# ----------------------------------------------------------------------------
# 图像预处理：墨迹掩码
# ----------------------------------------------------------------------------
def _otsu(values_uint8):
    hist = np.bincount(values_uint8.reshape(-1), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128
    omega = np.cumsum(hist)
    mu = np.cumsum(hist * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (total - omega)
    denom[denom == 0] = 1e-9
    sigma_b = (mu_t * omega - mu * total) ** 2 / denom
    return int(np.argmax(sigma_b))


def load_rgb(path):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    else:
        im = im.convert("RGB")
    return im


def ink_mask_from_image(pil_img, roi=None, prep="flat", thr_scale=1.0, invert=None):
    """
    从图像提取墨迹浮点掩码（0..1）。
    prep:
      flat     —— 假设背景为纯色/近纯色：以图像（或 ROI）边缘中位色为背景色，按色差阈值分割。
      adaptive —— 背景不均匀时（渐变、照片、透视、光晕）：用大尺度局部均值作背景估计，按亮度偏差分割。
    invert: None 自动；True 表示文字比背景亮；False 表示文字比背景暗（仅 adaptive 模式用）。
    返回 (ink_float[H,W], info)
    """
    arr = np.asarray(pil_img, np.float32)
    if roi is not None:
        x, y, w, h = roi
        arr = arr[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]
    H, W = arr.shape[:2]
    info = {"prep": prep, "width": W, "height": H}
    if H < 4 or W < 4:
        return np.zeros((H, W), np.float32), info

    if prep == "adaptive":
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        if ndi is not None:
            sigma = max(6.0, min(H, W) / 12.0)
            local = ndi.gaussian_filter(lum, sigma=sigma)
        else:
            local = np.full_like(lum, float(np.median(lum)))
        diff = lum - local
        if invert is None:
            # 比较正负两侧极值的“稀有度”：文字占面积较小且偏离更强的一侧
            pos = np.clip(diff, 0, None)
            neg = np.clip(-diff, 0, None)
            invert = True if np.percentile(pos, 99.5) >= np.percentile(neg, 99.5) else False
        d = diff if invert else -diff
        dp = np.clip(d, 0, None)
        scale = float(np.percentile(dp, 99.7)) or 1.0
        d8 = np.clip(dp / scale * 255.0, 0, 255).astype(np.uint8)
        thr = max(40, int(_otsu(d8) * thr_scale))
        ink = (d8 >= thr).astype(np.float32)
        # 软边：保留抗锯齿强度
        soft = np.clip((dp / scale * 255.0 - thr * 0.45) / max(1.0, 255.0 - thr * 0.45), 0, 1)
        ink = soft.astype(np.float32)
        info.update({"thr": thr, "invert": bool(invert)})
        info["ink_fraction"] = float(ink.mean())
        info["complex_bg"] = False
        return ink, info

    # flat 模式
    b = 2
    border = np.concatenate([
        arr[:b].reshape(-1, 3), arr[-b:].reshape(-1, 3),
        arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    dist = np.max(np.abs(arr - bg), axis=2)          # 0..255
    border_dist = np.max(np.abs(border - bg), axis=1)
    uniform = float((border_dist <= 26).mean())
    hist_in = np.clip(dist, 0, 255).astype(np.uint8)
    otsu = _otsu(hist_in)
    thr = int(max(26, min(200, otsu * thr_scale)))
    ink = np.clip((dist - thr * 0.55) / max(1.0, (thr * 1.6 - thr * 0.55)), 0, 1).astype(np.float32)
    ink = np.where(dist > thr, np.maximum(ink, 0.51), ink * 0.4).astype(np.float32)
    info.update({
        "bg": [int(v) for v in bg],
        "border_uniformity": round(uniform, 3),
        "otsu": int(otsu),
        "thr": thr,
        "ink_fraction": round(float((dist > thr).mean()), 4),
    })
    info["complex_bg"] = bool(uniform < 0.62 or (dist > thr).mean() > 0.38)
    return ink, info


# ----------------------------------------------------------------------------
# 切片 / 分割
# ----------------------------------------------------------------------------
def _runs(active: np.ndarray):
    runs = []
    start = None
    for i, v in enumerate(active):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(active) - 1))
    return runs


def find_lines(mask_bool: np.ndarray, min_h=6, min_ink=8):
    H, W = mask_bool.shape
    row = mask_bool.sum(axis=1)
    active = row >= 1
    runs = _runs(active)
    if not runs:
        return []
    hs = [b - a + 1 for a, b in runs if mask_bool[a:b + 1].sum() >= min_ink and (b - a + 1) >= 3]
    med = float(np.median(hs)) if hs else 12.0
    gap_allow = max(2, int(round(0.28 * med)))
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        if a - merged[-1][1] - 1 <= gap_allow:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        seg = mask_bool[a:b + 1]
        if (b - a + 1) < min_h or seg.sum() < min_ink:
            continue
        xs = np.where(seg.any(axis=0))[0]
        if len(xs) == 0:
            continue
        out.append({"y0": int(a), "y1": int(b), "x0": int(xs.min()), "x1": int(xs.max())})
    # 竖向很近且在水平方向重叠的两段（典型：单个字形的上下分离部件，如拉海洛 I 的顶横、旧体 X 的顶横）
    # 合并为同一行；正常多行文本行距与行高之比远大于此阈值，不会误并。
    res = []
    for ln in out:
        if res:
            prev = res[-1]
            gap = ln["y0"] - prev["y1"] - 1
            hp = prev["y1"] - prev["y0"] + 1
            hc = ln["y1"] - ln["y0"] + 1
            ov = min(prev["x1"], ln["x1"]) - max(prev["x0"], ln["x0"]) + 1
            wmin = max(1, min(prev["x1"] - prev["x0"] + 1, ln["x1"] - ln["x0"] + 1))
            if gap <= max(2, int(0.40 * min(hp, hc))) and ov >= 0.5 * wmin:
                prev["y1"] = ln["y1"]
                prev["x0"] = min(prev["x0"], ln["x0"])
                prev["x1"] = max(prev["x1"], ln["x1"])
                continue
        res.append(dict(ln))
    return res


def _crop_tight_rows(mask: np.ndarray, x0: int, x1: int):
    sub = mask[:, x0:x1 + 1]
    ys = np.where(sub.max(axis=1) > 0.20)[0]
    if len(ys) == 0:
        return None, None
    return sub[ys.min():ys.max() + 1], (int(ys.min()), int(ys.max()))


class Cell:
    __slots__ = ("x0", "x1", "y0", "y1", "mask", "norm", "aspect", "index", "split", "line", "score", "best_idx")

    def __init__(self, x0, x1, y0, y1, mask, norm, aspect):
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        self.mask = mask
        self.norm = norm
        self.aspect = aspect
        self.index = -1
        self.split = False
        self.line = -1
        self.score = None
        self.best_idx = None


def _make_cell(line_mask, x0, x1, y_off):
    sub = line_mask[:, x0:x1 + 1]
    ys = np.where(sub.max(axis=1) > 0.20)[0]
    if len(ys) == 0:
        return None
    crop = sub[ys.min():ys.max() + 1]
    norm, aspect = norm_from_ink(crop)
    return Cell(x0, x1, int(y_off + ys.min()), int(y_off + ys.max()), crop, norm, aspect)


def _best_coarse_of_mask(matcher, cell, font=None):
    """快速粗匹配（零位移 Dice + 纵横比惩罚），返回 (score, cand_idx)。"""
    s, i, _, _ = matcher.coarse_best(cell.norm, cell.aspect, font=font)
    return s, i


class _LineCtx:
    """一行的分割上下文：候选边界、各切块的紧致归一化字形（跨字体/阈值档复用）。"""
    def __init__(self, line_mask, y_off):
        self.line_mask = line_mask
        self.y_off = y_off
        H, W = line_mask.shape
        self.W = W
        active = line_mask.max(axis=0) > 0.20
        self.runs = _runs(active)
        ys = np.where(line_mask.max(axis=1) > 0.20)[0]
        self.band_h = int(ys.max() - ys.min() + 1) if len(ys) else H
        colink = line_mask.sum(axis=0)
        B = set()
        for a, b in self.runs:
            B.add(a)
            B.add(b + 1)
        for a, b in self.runs:
            for x in range(a + 1, b):
                if colink[x] <= colink[x - 1] and colink[x] <= colink[x + 1]:
                    B.add(x)
                    B.add(x + 1)
        self.B = sorted(x for x in B if 0 <= x <= W)
        self.min_w = max(3, int(round(0.10 * self.band_h)))
        self.max_w = int(round(1.95 * self.band_h)) + 4
        self.cell_cache = {}
        self.seg_cache = {}

    def seg_cell(self, a, b):
        key = (a, b)
        if key in self.cell_cache:
            return self.cell_cache[key]
        sub = self.line_mask[:, a:b]
        if not (sub.max(axis=0) > 0.20).any():
            self.cell_cache[key] = None
            return None
        tc = _tight_cell_from_mask(sub)
        self.cell_cache[key] = tc
        return tc


def _dp_segment_line(matcher, ctx, font=None, min_seg=0.82, pen=0.86):
    """
    整行动态规划分割（限定单一字体的模板集合）：在候选边界（列投影游程边界 + 墨迹局部低谷）上做 DP，
    以“字形模板匹配得分 - pen”为收益，找覆盖整行的最优字形切分序列。
    仅用零位移粗匹配（快）。失败（无可行路径）返回 None。
    ctx 为 _LineCtx（跨字体/跨阈值档共享候选边界与切块归一化结果）。
    """
    line_mask = ctx.line_mask
    y_off = ctx.y_off
    runs = ctx.runs
    B = ctx.B
    min_w, max_w = ctx.min_w, ctx.max_w
    if not runs:
        return []
    if len(B) < 2:
        return None
    import bisect
    seg_cache = {}   # 按字体缓存 (score, idx, tc)，不能跨字体共用分数

    def eval_seg(a, b):
        key = (a, b)
        if key in seg_cache:
            return seg_cache[key]
        tc = ctx.seg_cell(a, b)
        if tc is None:
            seg_cache[key] = None
            return None
        s, idx, dice, apen = matcher.coarse_best(tc.norm, tc.aspect, font=font)
        # 点状小标点模板（句点/逗号/短横等，墨迹高度 < 0.35em）在路径收益里额外扣分：
        # 它们仍能作为合法字形出现，但可避免把带分离小点的字形（如拉海洛 I、旧体 X）
        # 拆成一堆“高分小点”而得分更高。
        h_em = matcher.entries[idx].get("h_em")
        tiny_pen = 0.09 if (h_em is not None and h_em < 0.35) else 0.0
        res = (s, idx, tc, tiny_pen)
        seg_cache[key] = res
        return res

    NEG = -1e18
    dp = {B[0]: (0.0, None, None)}
    for bi in range(1, len(B)):
        b = B[bi]
        best_tot, best_prev, best_seg = NEG, None, None
        pa = B[bi - 1]
        pe = dp.get(pa)
        if pe is not None and not (line_mask[:, pa:b].max(axis=0) > 0.20).any():
            best_tot, best_prev, best_seg = pe[0], pa, None
        lo = bisect.bisect_left(B, b - max_w)
        hi = bisect.bisect_right(B, b - min_w)
        for ai in range(lo, hi):
            a = B[ai]
            if a >= b:
                break
            ea = dp.get(a)
            if ea is None:
                continue
            r = eval_seg(a, b)
            if r is None or r[0] < min_seg:
                continue
            tot = ea[0] + (r[0] - pen - r[3])
            if tot > best_tot + 1e-9:
                best_tot, best_prev, best_seg = tot, a, r
        if best_prev is not None:
            dp[b] = (best_tot, best_prev, best_seg)

    end = B[-1]
    if end not in dp:
        return None
    pieces = []
    cur = end
    guard = 0
    while cur != B[0] and guard < 4096:
        guard += 1
        tot, prev, seg = dp[cur]
        if prev is None:
            return None
        if seg is not None:
            pieces.append((prev, cur, seg))
        cur = prev
    if cur != B[0] or not pieces:
        return None
    pieces.reverse()
    if len(pieces) > 200:
        return None
    cells = []
    for a, b, (s, idx, tc, _tp) in pieces:
        c = Cell(a + int(tc.x0), a + int(tc.x1), y_off + int(tc.y0), y_off + int(tc.y1),
                 tc.mask, tc.norm, tc.aspect)
        c.score = s
        c.best_idx = idx
        # 是否“切进了某个列投影游程内部”（= 字形紧贴/粘连，需要复核）
        cut_inside = False
        for rs, re_ in runs:
            if b <= rs or a > re_:
                continue
            if not (a <= rs and b >= re_ + 1):
                cut_inside = True
                break
        c.split = cut_inside
        cells.append(c)
    return cells


def _apply_ligature_rules(matcher, cells, line_mask, y_off, font_id):
    """字体特有的同形组合规则。
    索拉里斯通用体：《鸣潮百科》对照表中 '.' 的字形恰为两个并排小点（与 ',' 的单点不同）。
    DP 可能把每个小点单独识别为 ','（两个 '' 模板得分甚至略高于 '.'），
    这里把紧邻的两个逗号状小点在合并后能高分匹配 '.' 时合并为一个句点。
    """
    if font_id != "solaris" or len(cells) < 2:
        return cells, []
    entries = matcher.entries
    out, notes = [], []
    i = 0
    while i < len(cells):
        merged = False
        if i + 1 < len(cells):
            c1, c2 = cells[i], cells[i + 1]
            gap = c2.x0 - c1.x1 - 1
            h1, h2 = c1.y1 - c1.y0 + 1, c2.y1 - c2.y0 + 1
            hh = min(h1, h2)
            aligned = abs(c1.y0 - c2.y0) <= max(2, 0.25 * hh) and abs(c1.y1 - c2.y1) <= max(2, 0.25 * hh)
            if gap <= max(1, int(round(0.35 * hh))) and aligned:
                s1, i1 = _best_coarse_of_mask(matcher, c1, font="solaris")
                s2, i2 = _best_coarse_of_mask(matcher, c2, font="solaris")
                if entries[i1]["ch"] == "," and entries[i2]["ch"] == "," and s1 >= 0.80 and s2 >= 0.80:
                    y0 = min(c1.y0, c2.y0) - y_off
                    y1 = max(c1.y1, c2.y1) - y_off
                    sub = line_mask[y0:y1 + 1, c1.x0:c2.x1 + 1]
                    tc = _tight_cell_from_mask(sub)
                    if tc is not None:
                        sc, ic, _, _ = matcher.coarse_best(tc.norm, tc.aspect, font="solaris")
                        if entries[ic]["ch"] == "." and sc >= 0.80:
                            comb = Cell(c1.x0 + int(tc.x0), c1.x0 + int(tc.x1),
                                        y_off + y0 + int(tc.y0), y_off + y0 + int(tc.y1),
                                        tc.mask, tc.norm, tc.aspect)
                            comb.score, comb.best_idx = sc, ic
                            out.append(comb)
                            notes.append("solaris_dot_merged")
                            i += 2
                            merged = True
        if not merged:
            out.append(cells[i])
            i += 1
    return out, notes


def _post_merge_cells(matcher, cells, line_mask, y_off, font_id):
    """分割后合并校验：DP 偶尔会把一个多部件字形拆成两个各自都能匹配到模板的单元
    （典型：联邦文字 W = 小方块 + 大弯钩，被拆成 '.' + 'S'；索拉里斯句点 = 两个逗号状小点）。
    若相邻两格间距小、合并后能高分（≥0.90）匹配某个模板，且合并分不低于两者中较高分 - 0.045，
    则合并为一个字形。"""
    entries = matcher.entries
    notes = []
    changed = True
    guard = 0
    while changed and guard < 100:
        guard += 1
        changed = False
        i = 0
        while i < len(cells) - 1:
            c1, c2 = cells[i], cells[i + 1]
            gap = c2.x0 - c1.x1 - 1
            h = max(c1.y1 - c1.y0 + 1, c2.y1 - c2.y0 + 1)
            if gap <= max(2, int(round(0.20 * h))):
                y0 = min(c1.y0, c2.y0) - y_off
                y1 = max(c1.y1, c2.y1) - y_off
                sub = line_mask[y0:y1 + 1, c1.x0:c2.x1 + 1]
                tc = _tight_cell_from_mask(sub)
                if tc is not None:
                    sc, ic, _, _ = matcher.coarse_best(tc.norm, tc.aspect, font=font_id)
                    if sc >= 0.80:
                        cand = matcher.candidates(tc.norm, tc.aspect, font=font_id, topk=1, shift=2)
                        if cand:
                            sf = cand[0]["score"]
                            ic = cand[0]["idx"]
                            f1 = matcher.candidates(c1.norm, c1.aspect, font=font_id, topk=1, shift=2)[0]["score"]
                            f2 = matcher.candidates(c2.norm, c2.aspect, font=font_id, topk=1, shift=2)[0]["score"]
                            if sf >= 0.86 and sf >= max(f1, f2) - 0.035:
                                comb = Cell(c1.x0 + int(tc.x0), c1.x0 + int(tc.x1),
                                            y_off + y0 + int(tc.y0), y_off + y0 + int(tc.y1),
                                            tc.mask, tc.norm, tc.aspect)
                                comb.score, comb.best_idx = max(sc, sf), ic
                                comb.split = bool(c1.split or c2.split)
                                cells[i:i + 2] = [comb]
                                notes.append("post_merged:%s+%s->%s" % (entries[c1.best_idx]["ch"] if c1.best_idx is not None else "?",
                                                                         entries[c2.best_idx]["ch"] if c2.best_idx is not None else "?",
                                                                         entries[ic]["label"]))
                                changed = True
                                continue
            i += 1
    return cells, notes


def _quick_font_order(matcher, line_mask, y_off):
    """用列投影原子在各字体下的快速粗匹配得分给字体排序（较可能解释该行的字体排前面）。"""
    active = line_mask.max(axis=0) > 0.20
    runs = _runs(active)
    sums = {fid: 0.0 for fid in matcher.font_idx}
    cnt = 0
    step = max(1, len(runs) // 24)
    for a, b in runs[::step]:
        c = _make_cell(line_mask, a, b, y_off)
        if c is None:
            continue
        cnt += 1
        for fid in matcher.font_idx:
            s, _, _, _ = matcher.coarse_best(c.norm, c.aspect, font=fid)
            sums[fid] += s
    if cnt == 0:
        return list(matcher.font_idx.keys())
    return sorted(matcher.font_idx.keys(), key=lambda f: -sums[f] / cnt)


def segment_line_best_font(matcher, line_mask: np.ndarray, y_off: int):
    """对整行按字体逐一做 DP 分割，选出最能解释该行字形的字体。返回 (cells, font_id, notes) 或 (None, None, [])。"""
    order = _quick_font_order(matcher, line_mask, y_off)
    ctx = _LineCtx(line_mask, y_off)
    if not ctx.runs:
        return None, None, []
    results = []
    for min_seg, pen in ((0.82, 0.86), (0.74, 0.78), (0.66, 0.70)):
        for oi, fid in enumerate(order):
            cells = _dp_segment_line(matcher, ctx, font=fid, min_seg=min_seg, pen=pen)
            if cells:
                scores = [c.score for c in cells]
                results.append({"font": fid, "mean": float(np.mean(scores)), "min": float(np.min(scores)),
                                "n": len(cells), "stage": min_seg, "cells": cells})
                results.sort(key=lambda r: (-r["mean"], -r["stage"]))
                if results[0]["font"] == fid and results[0]["mean"] >= 0.93:
                    # 当前字体已能高置信解释整行，无需再试其他字体
                    break
                if oi == 0 and results[0]["font"] == fid and results[0]["mean"] >= 0.88 and results[0]["stage"] >= 0.82:
                    # 快速排序认为最可能的字体在严格档下已有较高校准度，直接采用
                    break
        if results:
            results.sort(key=lambda r: (-r["mean"], -r["stage"]))
            if results[0]["mean"] >= 0.88:
                break
    if not results:
        return None, None, []
    results.sort(key=lambda r: (-r["mean"], -r["stage"]))
    best = results[0]
    cells, mnotes = _post_merge_cells(matcher, best["cells"], line_mask, y_off, best["font"])
    cells, lnotes = _apply_ligature_rules(matcher, cells, line_mask, y_off, best["font"])
    return cells, best["font"], mnotes + lnotes


def segment_line_into_cells(matcher, line_mask: np.ndarray, y_off: int, merge_pass: bool = True):
    """把一行墨迹掩码分割为字形单元。返回 (cells, font_hint, notes)。
    优先按字体逐一做整行 DP 分割；全部失败时回退启发式（原子+合并+拆分，font_hint=None）。"""
    H, W = line_mask.shape
    if (line_mask > 0.20).any():
        cells, font_id, notes = segment_line_best_font(matcher, line_mask, y_off)
        if cells is not None:
            cleaned = []
            for c in cells:
                area = float(c.mask.sum())
                if area < 2.5 or (c.mask.shape[0] <= 1 and c.mask.shape[1] <= 1):
                    continue
                cleaned.append(c)
            for i, c in enumerate(cleaned):
                c.index = i
            return cleaned, font_id, notes
    return _segment_line_heuristic(matcher, line_mask, y_off, merge_pass=merge_pass), None, []


def _segment_line_heuristic(matcher, line_mask: np.ndarray, y_off: int, merge_pass: bool = True):
    """启发式：列投影原子 + 模板引导的合并/拆分（DP 分割失败时的回退）。"""
    H, W = line_mask.shape
    colactive = line_mask.max(axis=0) > 0.20
    runs = _runs(colactive)
    cells = []
    for a, b in runs:
        c = _make_cell(line_mask, a, b, y_off)
        if c is None:
            continue
        if c.mask.size < 2:
            continue
        cells.append(c)
    if not cells:
        return []
    line_h = max(1, int(np.percentile([c.y1 - c.y0 + 1 for c in cells], 80)))
    max_gap_merge = max(2, int(round(0.14 * line_h)))

    # ---- 合并：同一字形的分离部件（这些字体是镂空模板风格，字形常由多块组成）----
    # 左到右立即合并：若相邻两块的合并体是一个高分完整字形，且合并后评分不显著低于
    # 任意一块单独成字的评分，则合并。（例：Solaris 句点 = 两个小点，每个小点单独看
    # 像逗号(≈0.95)，合并后 '.' ≈0.98；两个相邻完整字母合并后匹配不到高分模板，不会误合并。）
    if merge_pass and len(cells) > 1:
        def sc(c):
            if c.score is None:
                s, idx = _best_coarse_of_mask(matcher, c)
                c.score, c.best_idx = s, idx
            return c.score, c.best_idx

        i = 0
        while i < len(cells) - 1:
            c1, c2 = cells[i], cells[i + 1]
            gap = c2.x0 - c1.x1 - 1
            merged_ok = False
            if gap <= max_gap_merge:
                y0 = min(c1.y0, c2.y0) - y_off
                y1 = max(c1.y1, c2.y1) - y_off
                x0, x1 = c1.x0, c2.x1
                sub = line_mask[y0:y1 + 1, x0:x1 + 1]
                ys = np.where(sub.max(axis=1) > 0.20)[0]
                if len(ys) > 0:
                    crop = sub[ys.min():ys.max() + 1]
                    norm, asp = norm_from_ink(crop)
                    comb = Cell(x0, x1, y_off + y0 + int(ys.min()), y_off + y0 + int(ys.max()), crop, norm, asp)
                    s_comb, idx_comb = _best_coarse_of_mask(matcher, comb)
                    s1, _ = sc(c1)
                    s2, _ = sc(c2)
                    if s_comb >= 0.86 and s_comb >= max(s1, s2) - 0.025:
                        comb.score, comb.best_idx = s_comb, idx_comb
                        cells[i:i + 2] = [comb]
                        merged_ok = True
            if not merged_ok:
                i += 1

    # ---- 拆分：相连/粘连的多个字形（列投影无法分开时，用模板评分的动态规划找最佳切分）----
    def dp_split(cell):
        s_single, _ = _best_coarse_of_mask(matcher, cell)
        if s_single >= 0.87 and cell.mask.shape[1] <= 1.25 * cell.mask.shape[0]:
            return [cell]
        Hc, Wc = cell.mask.shape
        if Wc < 8 or Wc > 4.2 * Hc + 8 or Hc < 6:
            return [cell]
        col = cell.mask.sum(axis=0)
        cand = {0, Wc}
        order = np.argsort(col)
        taken = 0
        for xi in order:
            xi = int(xi)
            if 1 <= xi <= Wc - 2:
                cand.add(xi)
                taken += 1
                if taken >= 16:
                    break
        B = sorted(cand)
        min_w = max(3, int(round(0.10 * Hc)))
        max_w = int(round(1.95 * Hc)) + 4
        seg_cache = {}

        def seg(a, b):
            key = (a, b)
            if key in seg_cache:
                return seg_cache[key]
            sub = cell.mask[:, a:b]
            tc = _tight_cell_from_mask(sub)
            if tc is None:
                seg_cache[key] = None
                return None
            s, idx = _best_coarse_of_mask(matcher, tc)
            res = (s, idx, tc)
            seg_cache[key] = res
            return res

        dp = {0: (0.0, None)}
        for b in B:
            if b == 0:
                continue
            best_tot, best_prev = -1e9, None
            for a in B:
                if a >= b:
                    break
                if a not in dp:
                    continue
                if b - a < min_w or b - a > max_w:
                    continue
                r = seg(a, b)
                if r is None or r[0] < 0.80:
                    continue
                tot = dp[a][0] + r[0]
                if tot > best_tot:
                    best_tot, best_prev = tot, a
            if best_prev is not None:
                dp[b] = (best_tot, best_prev)
        if Wc not in dp or dp[Wc][1] is None:
            return [cell]
        pieces = []
        cur = Wc
        while cur != 0:
            prev = dp[cur][1]
            if prev is None:
                return [cell]
            r = seg(prev, cur)
            if r is None:
                return [cell]
            pieces.append((r, prev, cur))
            cur = prev
        pieces.reverse()
        if len(pieces) <= 1 or len(pieces) > 6:
            return [cell]
        if s_single >= 0.90:
            return [cell]
        out = []
        for (s, idx, tc), a, b in pieces:
            if s < max(0.84, s_single + 0.03):
                return [cell]
            c = Cell(cell.x0 + a + tc.x0, cell.x0 + a + tc.x1,
                     cell.y0 + tc.y0, cell.y0 + tc.y1, tc.mask, tc.norm, tc.aspect)
            c.split = True
            out.append(c)
        return out

    if W >= 8:
        new_cells = []
        for c in cells:
            new_cells.extend(dp_split(c))
        cells = new_cells

    # 过滤极小噪点（面积过小且宽高都很小）
    cleaned = []
    for c in cells:
        area = float(c.mask.sum())
        if area < 2.5 or (c.mask.shape[0] <= 1 and c.mask.shape[1] <= 1):
            continue
        cleaned.append(c)
    cells = cleaned
    for i, c in enumerate(cells):
        c.index = i
    return cells


def _tight_cell_from_mask(mask):
    if mask.size == 0:
        return None
    ys = np.where(mask.max(axis=1) > 0.20)[0]
    xs = np.where(mask.max(axis=0) > 0.20)[0]
    if len(ys) == 0 or len(xs) == 0:
        return None
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    norm, asp = norm_from_ink(crop)
    c = Cell(int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()), crop, norm, asp)
    return c


def attach_spaces(cells, band_h):
    """兜底的空格判定：按行高与字宽的经验阈值。"""
    if len(cells) < 2:
        return [False] * len(cells)
    widths = [c.x1 - c.x0 + 1 for c in cells]
    med_w = float(np.median(widths))
    gaps = [cells[i + 1].x0 - cells[i].x1 - 1 for i in range(len(cells) - 1)]
    thr = max(3.0, 0.36 * band_h, 0.42 * med_w)
    return [g >= thr for g in gaps]


def detect_spaces(matcher, per_cell, cells, band_h):
    """几何法空格判定：用字体度量（advance / 墨迹左右边界）预测相邻字形“无缝排版”时的间隙，
    再用实际间隙相对预测值的残差（扣除整体字距 tracking 的中位数后）判断是否插入了空格。"""
    n = len(cells)
    if n < 2:
        return [False] * n
    entries = matcher.entries
    em_est, space_em_list = [], []
    for ev, c in zip(per_cell, cells):
        top = ev.get("top")
        if not top:
            continue
        e = entries[top["idx"]]
        h_em = e.get("h_em")
        if h_em and h_em > 0.15:
            em_est.append((c.y1 - c.y0 + 1) / h_em)
        if e.get("space_adv"):
            space_em_list.append(e["space_adv"])
    if not em_est:
        return attach_spaces(cells, band_h)
    em_px = float(np.median(em_est))
    space_em = float(np.median(space_em_list)) if space_em_list else 0.30
    residuals = []
    for i in range(n - 1):
        t1, t2 = per_cell[i].get("top"), per_cell[i + 1].get("top")
        act = cells[i + 1].x0 - cells[i].x1 - 1
        exp = None
        if t1 and t2:
            e1, e2 = entries[t1["idx"]], entries[t2["idx"]]
            if (e1.get("adv") is not None and e2.get("adv") is not None
                    and e1.get("xmax") is not None and e2.get("xmin") is not None):
                exp = (e1["adv"] - e1["xmax"] + e2["xmin"]) * em_px
        if exp is None:
            exp = 0.12 * em_px
        residuals.append(act - exp)
    track = float(np.median(residuals))
    thr = max(2.5, 0.45 * space_em * em_px)
    spaces = [False] * n
    for i, r in enumerate(residuals):
        if r - track >= thr:
            spaces[i] = True
    return spaces


# ----------------------------------------------------------------------------
# 评估与报告
# ----------------------------------------------------------------------------
def evaluate_cell(matcher, cell, font_id):
    cands = matcher.candidates(cell.norm, cell.aspect, font=font_id, topk=6, shift=2)
    if not cands:
        return {"top": None, "cands": [], "margin": 0.0, "status": "FAIL"}
    top = cands[0]
    # 同字体下，第一候选与“不同字符”的次候选的分差
    margin = 0.0
    second_ch = None
    for c in cands[1:]:
        if c["ch"] != top["ch"]:
            margin = top["score"] - c["score"]
            second_ch = c
            break
    if top["score"] < MIN_SCORE:
        status = "FAIL"
    elif top["score"] < OK_SCORE or margin < OK_MARGIN:
        status = "CHECK"
    else:
        status = "OK"
    return {"top": top, "cands": cands, "margin": round(margin, 5), "second_ch": second_ch, "status": status}


def evaluate_line(matcher, cells, band_h=None, forced_font=None, font_hint=None):
    """对一行单元做字体判别 + 逐字解码。返回 line dict（含 cells 解码信息）。
    forced_font: 完全指定字体（verify 用）；font_hint: 分割阶段给出的字体（仍计算字体评分与差距）。"""
    n = len(cells)
    if n == 0:
        return None
    if not band_h:
        band_h = float(np.percentile([c.y1 - c.y0 + 1 for c in cells], 90))
    # 1) 每个单元在全部字体上做候选匹配
    all_cands = []
    for c in cells:
        all_cands.append(matcher.candidates(c.norm, c.aspect, font=None, topk=6, shift=2))

    font_scores = {}
    for fid in matcher.font_idx:
        vals = []
        for cands in all_cands:
            best = 0.0
            for cd in cands:
                if cd["font"] == fid:
                    best = cd["score"]
                    break
            vals.append(best)
        font_scores[fid] = float(np.mean(vals)) if vals else 0.0
    ranked = sorted(font_scores.items(), key=lambda kv: -kv[1])

    if forced_font:
        font_id = forced_font
        font_margin = None
    elif font_hint:
        font_id = font_hint
        others = [v for k, v in font_scores.items() if k != font_id]
        font_margin = font_scores.get(font_id, 0.0) - (max(others) if others else 0.0)
        ranked = sorted(font_scores.items(), key=lambda kv: -kv[1])
    else:
        font_id = ranked[0][0]
        font_margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else 1.0

    # 2) 在选定字体下逐字评估
    per_cell = []
    for c in cells:
        ev = evaluate_cell(matcher, c, font_id)
        # 全字体最佳候选（用于交叉检查字体是否选对）
        global_top = all_cands[c.index][0] if c.index < len(all_cands) else None
        ev["cell"] = c
        ev["global_top"] = global_top
        per_cell.append(ev)

    # 3) 文字组装（空格）
    spaces = detect_spaces(matcher, per_cell, cells, band_h)
    text_parts = []
    for i, ev in enumerate(per_cell):
        if i > 0 and spaces[i - 1]:
            text_parts.append(" ")
        text_parts.append(ev["top"]["ch"] if ev["top"] else "?")
    text = "".join(text_parts)

    statuses = [ev["status"] for ev in per_cell]
    worst = "OK"
    for s in statuses:
        if STATUS_RANK[s] > STATUS_RANK[worst]:
            worst = s
    notes = []
    if font_margin is not None and font_margin < 0.025:
        notes.append("字体判定差距偏小（%.3f），可能为近似字体或混合字体" % font_margin)
    for ev in per_cell:
        if ev["global_top"] and ev["global_top"]["font"] != font_id and ev["global_top"]["score"] > (ev["top"]["score"] if ev["top"] else 0) + 0.02:
            notes.append("第 %d 格全字体最佳候选属于 %s（%s），与行字体不一致，需复核" % (
                ev["cell"].index + 1, ev["global_top"]["font_name"], ev["global_top"]["label"]))
        if ev["cell"].split:
            notes.append("第 %d 格由粘连字形拆分而来，需复核" % (ev["cell"].index + 1))
    if font_id == "septimont" and any(ev["top"] and ev["top"]["ch"] in ("J", "Z") for ev in per_cell):
        notes.append("七丘文字不识别 J/Z（《鸣潮百科》说明未出现其写法）")

    return {
        "font": font_id,
        "font_name": find_font_name(matcher, font_id),
        "font_scores": {k: round(v, 4) for k, v in ranked},
        "font_margin": None if font_margin is None else round(float(font_margin), 4),
        "text": text,
        "status": worst,
        "spaces": spaces,
        "cells": per_cell,
        "notes": notes,
        "line_h": float(band_h),
    }


def find_font_name(matcher, fid):
    for e in matcher.entries:
        if e["font"] == fid:
            return e["font_name"]
    return fid


def resolve_font_id(meta, value):
    if not value or value == "auto":
        return None
    v = value.strip().lower()
    # 兼容旧写法：lahai → lahai-roi
    v = {"lahai": "lahai-roi"}.get(v, v)
    for f in meta["fonts"]:
        if v in (f["id"].lower(), f["name"].lower(), f["en"].lower()):
            return f["id"]
    raise SystemExit("未知 --font %s；可选：auto, %s" % (value, ", ".join(f["id"] for f in meta["fonts"])))


# ----------------------------------------------------------------------------
# 绘制辅助
# ----------------------------------------------------------------------------
def pil_label_font(size=16):
    return cjk_font(size)


def draw_label(draw, xy, text, size=16, fill=(20, 20, 20), bg=(255, 255, 255)):
    f = pil_label_font(size)
    x, y = xy
    try:
        bbox = draw.textbbox((0, 0), text, font=f)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:
        w, h = len(text) * size // 2, size
    if bg is not None:
        draw.rectangle([x, y, x + w + 4, y + h + 4], fill=bg)
    draw.text((x + 2, y + 2), text, font=f, fill=fill)
    return w + 4, h + 4


def upscale_crop(ink_crop, target_h=120, pad=8, bg=255, fg=0):
    """把墨迹掩码裁剪块渲染成放大后的对比图（白底黑字）。"""
    a = (ink_crop * 255).clip(0, 255)
    im = Image.fromarray((bg - a * (255 - fg) / 255.0).clip(0, 255).astype(np.uint8))
    h, w = ink_crop.shape
    scale = max(1.0, target_h / float(max(1, h)))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    nh = max(nh, target_h)
    im = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (nw + 2 * pad, target_h + 2 * pad), (bg, bg, bg))
    canvas.paste(im.convert("RGB"), (pad, pad))
    return canvas


# ----------------------------------------------------------------------------
# 解码主流程
# ----------------------------------------------------------------------------
def decode_image(args, meta, matcher):
    img_path = args.image
    pil = load_rgb(img_path)
    scale = float(getattr(args, "scale", 1.0) or 1.0)
    if scale != 1.0:
        W0, H0 = pil.size
        pil = pil.resize((max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))), Image.LANCZOS)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    out_dir = args.out or os.path.join(os.getcwd(), "wuwa_out", stem)
    os.makedirs(out_dir, exist_ok=True)
    forced_font = resolve_font_id(meta, args.font)

    def _sc(v):
        return int(round(float(v) * scale))

    rois = []
    if args.roi:
        for r in args.roi:
            parts = [float(v) for v in r.replace("，", ",").split(",")]
            if len(parts) != 4:
                raise SystemExit("--roi 需要 x,y,w,h")
            rois.append((_sc(parts[0]), _sc(parts[1]), _sc(parts[2]), _sc(parts[3])))
    boxes = []
    if args.boxes:
        for chunk in args.boxes:
            for b in chunk.split(";"):
                b = b.strip()
                if not b:
                    continue
                parts = [float(v) for v in b.replace("，", ",").split(",")]
                if len(parts) != 4:
                    raise SystemExit("--boxes 需要形如 \"x,y,w,h;x,y,w,h\"")
                boxes.append((_sc(parts[0]), _sc(parts[1]), _sc(parts[2]), _sc(parts[3])))

    lines_out = []   # 每条线：包含 cells + 解码
    infos = []
    W, H = pil.size

    if boxes:
        # ---- 手动框模式：每个 box 为一个字形单元 ----
        arr = np.asarray(pil, np.float32)
        # 估计全局背景色
        b = 2
        border = np.concatenate([
            arr[:b].reshape(-1, 3), arr[-b:].reshape(-1, 3),
            arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3)], axis=0)
        bg = np.median(border, axis=0)
        cells = []
        for (x, y, w, h) in boxes:
            x = max(0, x); y = max(0, y)
            sub = arr[y:y + h, x:x + w]
            dist = np.max(np.abs(sub - bg), axis=2)
            mx = float(dist.max())
            if mx < 20:
                continue
            norm_d = np.clip(dist / mx, 0, 1)
            ys = np.where(norm_d.max(axis=1) > 0.22)[0]
            xs = np.where(norm_d.max(axis=0) > 0.22)[0]
            if len(ys) == 0 or len(xs) == 0:
                continue
            crop = norm_d[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            nm, asp = norm_from_ink(crop)
            c = Cell(x + int(xs.min()), x + int(xs.max()), y + int(ys.min()), y + int(ys.max()), crop, nm, asp)
            cells.append(c)
        # 按 y 中心分组成行
        cells.sort(key=lambda c: ((c.y0 + c.y1) / 2.0, c.x0))
        rows = []
        for c in cells:
            cy = (c.y0 + c.y1) / 2.0
            placed = False
            for row in rows:
                rcy = np.mean([(cc.y0 + cc.y1) / 2.0 for cc in row])
                rh = np.mean([cc.y1 - cc.y0 + 1 for cc in row])
                if abs(cy - rcy) <= 0.55 * max(rh, c.y1 - c.y0 + 1):
                    row.append(c)
                    placed = True
                    break
            if not placed:
                rows.append([c])
        rows.sort(key=lambda row: np.mean([(cc.y0 + cc.y1) / 2.0 for cc in row]))
        for li, row in enumerate(rows):
            row.sort(key=lambda c: c.x0)
            for idx, c in enumerate(row):
                c.index = idx
                c.line = li
            ev = evaluate_line(matcher, row, max(c.y1 for c in row) - min(c.y0 for c in row) + 1, forced_font=forced_font)
            if ev:
                lines_out.append({"line_index": li, "cells": row, "eval": ev, "y0": min(c.y0 for c in row), "y1": max(c.y1 for c in row), "x0": min(c.x0 for c in row), "x1": max(c.x1 for c in row)})
        infos.append({"mode": "boxes", "boxes": len(boxes), "ink_fraction": None, "complex_bg": False})
    else:
        # ---- 自动模式：ROI（或整图）→ 墨迹 → 行 → 字形 ----
        regions = rois if rois else [(0, 0, W, H)]
        for ri, roi in enumerate(regions):
            rx, ry, rw, rh = roi
            ink, info = ink_mask_from_image(pil, roi=roi, prep=args.prep, thr_scale=args.thr_scale)
            info["roi"] = list(roi)
            infos.append(info)
            mask_bool = ink > 0.30
            lines = find_lines(mask_bool)
            if not lines:
                continue
            roi_lines = []
            for ln in lines:
                band = ink[ln["y0"]:ln["y1"] + 1, :]
                # 只取该行有墨迹的列范围
                cells, fhint, lnotes = segment_line_into_cells(matcher, band, ln["y0"], merge_pass=True)
                for c in cells:
                    c.x0 += rx; c.x1 += rx; c.y0 += ry; c.y1 += ry
                    c.line = len(roi_lines)
                if cells:
                    roi_lines.append({"cells": cells, "font_hint": fhint, "notes": lnotes,
                                      "y0": ln["y0"] + ry, "y1": ln["y1"] + ry,
                                      "x0": min(c.x0 for c in cells), "x1": max(c.x1 for c in cells)})
            for rl in roi_lines:
                ev = evaluate_line(matcher, rl["cells"], rl["y1"] - rl["y0"] + 1,
                                   forced_font=forced_font, font_hint=rl.get("font_hint"))
                if ev:
                    if rl.get("notes"):
                        merged_n = sum(1 for n in rl["notes"] if n == "solaris_dot_merged")
                        if merged_n:
                            ev["notes"].append("已按索拉里斯通用体规则把 %d 对紧邻小点（各像逗号）合并为句点 '.'（同形歧义，见 report.json）" % merged_n)
                        pm = [n for n in rl["notes"] if n.startswith("post_merged:")]
                        if pm:
                            ev["notes"].append("分割后合并校验合并了 %d 处相邻小块：%s" % (len(pm), "; ".join(pm[:6])))
                    lines_out.append({"cells": rl["cells"], "eval": ev, "y0": rl["y0"], "y1": rl["y1"], "x0": rl["x0"], "x1": rl["x1"]})

    # 重新编号行
    for li, ln in enumerate(lines_out):
        ln["line_index"] = li
        for idx, c in enumerate(ln["cells"]):
            c.index = idx
            c.line = li

    # ---- 写报告与可视化 ----
    report = build_report(img_path, W, H, lines_out, infos, forced_font)
    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    write_overlay(pil, lines_out, os.path.join(out_dir, "overlay.png"))
    write_line_artifacts(pil, lines_out, out_dir, matcher)

    # 控制台输出
    print("=" * 78)
    print("《鸣潮》字体识别与转写结果")
    print("来源（内部备案，默认无需在给用户的回答中复述）：" + ATTRIBUTION)
    print("=" * 78)
    if not lines_out:
        print("未检测到可识别的文字行。")
        print("建议：用 `slice --mode grid` 生成带坐标网格的放大切片，人工/AI 定位后用 --boxes 指定每个字形框重试；")
        print("      乱码或明显复杂的背景请先裁剪出纯净文字区域（--roi x,y,w,h）。")
    for li, ln in enumerate(lines_out):
        ev = ln["eval"]
        fm = ev["font_margin"]
        print("\n[行 %d] 字体：%s (%s)  | 字体判定差距：%s | 状态：%s" % (
            li + 1, ev["font_name"], ev["font"], ("%.3f" % fm) if fm is not None else "手动指定", ev["status"]))
        print("  转写：%s" % ev["text"])
        for evc in ev["cells"]:
            c = evc["cell"]
            top = evc["top"]
            alt = evc.get("second_ch")
            flag = "" if evc["status"] == "OK" else ("  <-- 需复核(%s)" % evc["status"])
            print("    #%02d x=%d..%d y=%d..%d -> %s  score=%.3f margin=%.3f%s" % (
                c.index + 1, c.x0, c.x1, c.y0, c.y1,
                top["label"] if top else "?", top["score"] if top else 0.0,
                evc["margin"] or 0.0, flag))
        for nt in ev["notes"]:
            print("  * " + nt)
    print("\n输出目录：%s" % out_dir)
    print("  report.json / overlay.png / 切分线图 lines/ / 复核拼图 review/")
    statuses = [ln["eval"]["status"] for ln in lines_out]
    if (not lines_out) or any(s != "OK" for s in statuses):
        print("\n[提醒] 存在失败或存疑：按 SKILL.md 第 5 节，回复用户时必须附上以下三个链接，推荐用户自行对照排查：")
        print("  文字对照表：https://wuwa.huijiwiki.com/p/830")
        print("  文字转换器：https://wuwa.huijiwiki.com/p/13817 （备用镜像：https://wuwapedia.github.io/WuWaFontConverter/ ）")
        print("  字体考据分类（含图片示例）：https://wuwa.huijiwiki.com/p/1382")
        print("  本地离线资源（如需自行对照/安装字体，可直接告知用户路径）：assets/offline/对照表/ 、assets/offline/鸣潮文字转换器_离线版.html 、assets/offline/鸣潮字体包.zip")
    return 0


def build_report(img_path, W, H, lines_out, infos, forced_font):
    lines = []
    full_text = []
    overall = "OK"
    for ln in lines_out:
        ev = ln["eval"]
        if STATUS_RANK[ev["status"]] > STATUS_RANK[overall]:
            overall = ev["status"]
        cells = []
        for evc in ev["cells"]:
            c = evc["cell"]
            top = evc["top"]
            cells.append({
                "index": c.index + 1,
                "bbox": [int(c.x0), int(c.y0), int(c.x1 - c.x0 + 1), int(c.y1 - c.y0 + 1)],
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
        lines.append({
            "line": ln["line_index"] + 1,
            "bbox": [int(ln["x0"]), int(ln["y0"]), int(ln["x1"] - ln["x0"] + 1), int(ln["y1"] - ln["y0"] + 1)],
            "font": ev["font"],
            "font_name": ev["font_name"],
            "font_scores": ev["font_scores"],
            "font_margin": ev["font_margin"],
            "text": ev["text"],
            "status": ev["status"],
            "notes": ev["notes"],
            "cells": cells,
        })
        full_text.append(ev["text"])
    return {
        "image": os.path.abspath(img_path),
        "image_size": [W, H],
        "source": {
            "wiki": "《鸣潮百科》灰机wiki",
            "home": "https://wuwa.huijiwiki.com/",
            "mapping_table": "https://wuwa.huijiwiki.com/p/830",
            "converter": "https://wuwa.huijiwiki.com/p/13817",
            "converter_backup": "https://wuwapedia.github.io/WuWaFontConverter/",
        },
        "attribution": ATTRIBUTION,
        "mode": "boxes" if infos and infos[0].get("mode") == "boxes" else "auto",
        "forced_font": forced_font,
        "overall_status": overall,
        "text": "\n".join(full_text),
        "preprocess": infos,
        "lines": lines,
    }


def write_overlay(pil, lines_out, path):
    im = pil.copy()
    dr = ImageDraw.Draw(im)
    fs = max(12, min(22, int(min(im.size) / 40)))
    for ln in lines_out:
        ev = ln["eval"]
        for evc in ev["cells"]:
            c = evc["cell"]
            top = evc["top"]
            color = (30, 170, 60) if evc["status"] == "OK" else ((230, 140, 20) if evc["status"] == "CHECK" else (220, 40, 40))
            dr.rectangle([c.x0, c.y0, c.x1, c.y1], outline=color, width=2)
            lbl = "%d:%s" % (c.index + 1, top["ch"] if top else "?")
            draw_label(dr, (c.x0, max(0, c.y0 - fs - 4)), lbl, size=fs, fill=(20, 20, 20), bg=(255, 255, 255))
    im.save(path)


def _render_cell_tile(evc, actual_upscaled, tmpl_imgs, tile_w, tile_h):
    """生成单格 tile：实际裁剪 + 最佳候选模板 + 次候选模板 + 文字标签。"""
    pad = 8
    label_h = 44
    cols = 1 + len(tmpl_imgs)
    w = cols * tile_w + (cols + 1) * pad
    h = tile_h + label_h + pad * 2
    tile = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(tile)
    evc_status = evc["status"]
    color = (20, 120, 40) if evc_status == "OK" else ((200, 110, 0) if evc_status == "CHECK" else (200, 30, 30))
    x = pad
    # actual
    a = actual_upscaled
    if a.height > tile_h or a.width > tile_w:
        sc = min(tile_w / a.width, tile_h / a.height)
        a = a.resize((max(1, int(a.width * sc)), max(1, int(a.height * sc))), Image.LANCZOS)
    tile.paste(a, (x + (tile_w - a.width) // 2, pad + (tile_h - a.height) // 2))
    dr.rectangle([x, pad, x + tile_w, pad + tile_h], outline=(60, 60, 60), width=2)
    x += tile_w + pad
    for ti, tim in enumerate(tmpl_imgs):
        tim2 = tim.resize((min(tile_w, tile_h), min(tile_w, tile_h)), Image.LANCZOS)
        tile.paste(tim2, (x + (tile_w - tim2.width) // 2, pad + (tile_h - tim2.height) // 2))
        dr.rectangle([x, pad, x + tile_w, pad + tile_h], outline=color if ti == 0 else (150, 150, 150), width=2)
        x += tile_w + pad
    c = evc["cell"]
    top = evc["top"]
    alt = evc.get("second_ch")
    line1 = "L%d#%02d -> %s  %.3f  [%s]" % (c.line + 1, c.index + 1, top["label"] if top else "?", top["score"] if top else 0, evc_status)
    if alt:
        line2 = "2nd: %s %.3f  margin %.3f" % (alt["label"], alt["score"], evc["margin"])
    else:
        line2 = "2nd: -  (no rival char)"
    draw_label(dr, (pad, tile_h + pad + 2), line1, size=15, fill=color, bg=(255, 255, 255))
    f = pil_label_font(13)
    dr.text((pad, tile_h + pad + 22), line2, font=f, fill=(90, 90, 90))
    return tile


def write_line_artifacts(pil, lines_out, out_dir, matcher, keep_cells=True):
    """切分防注意力涣散：每条线单独输出放大线图；每个字形输出对照拼图（实际 vs 候选模板）。"""
    lines_dir = os.path.join(out_dir, "lines")
    review_dir = os.path.join(out_dir, "review")
    os.makedirs(lines_dir, exist_ok=True)
    os.makedirs(review_dir, exist_ok=True)
    arr_rgb = np.asarray(pil, np.float32)
    W, H = pil.size

    review_tiles = []
    all_line_strips = []

    for ln in lines_out:
        li = ln["line_index"]
        ev = ln["eval"]
        lx0, ly0, lx1, ly1 = ln["x0"], ln["y0"], ln["x1"], ln["y1"]
        pad = 12
        cx0, cy0 = max(0, lx0 - pad), max(0, ly0 - pad)
        cx1, cy1 = min(W - 1, lx1 + pad), min(H - 1, ly1 + pad)
        crop = pil.crop((cx0, cy0, cx1 + 1, cy1 + 1))
        cw, ch = crop.size
        scale = max(1, int(round(900.0 / max(1, cw))))
        scale = min(scale, 4)
        crop_up = crop.resize((cw * scale, ch * scale), Image.LANCZOS)
        # 在放大线图上方加标题栏
        title_h = 40
        canvas = Image.new("RGB", (crop_up.width, crop_up.height + title_h), (255, 255, 255))
        canvas.paste(crop_up, (0, title_h))
        dr = ImageDraw.Draw(canvas)
        title = "L%d  font=%s  status=%s  |  %s" % (li + 1, ev["font_name"], ev["status"], ev["text"])
        dr.text((8, 8), title, font=pil_label_font(20), fill=(20, 20, 20))
        # 逐格小标注
        for evc in ev["cells"]:
            c = evc["cell"]
            x0 = (c.x0 - cx0) * scale
            x1 = (c.x1 - cx0 + 1) * scale
            y0 = (c.y0 - cy0) * scale + title_h
            y1 = (c.y1 - cy0 + 1) * scale + title_h
            color = (30, 160, 60) if evc["status"] == "OK" else ((230, 140, 20) if evc["status"] == "CHECK" else (220, 40, 40))
            dr.rectangle([x0, y0, x1, y1], outline=color, width=2)
            lbl = "%d:%s" % (c.index + 1, evc["top"]["label"] if evc["top"] else "?")
            dr.text((x0, max(title_h, y0 - 16)), lbl, font=pil_label_font(14), fill=color)
        line_path = os.path.join(lines_dir, "line_%02d.png" % (li + 1))
        canvas.save(line_path)
        all_line_strips.append(canvas)

        # 单格对照拼图
        tile_w = 112
        tile_h = 112
        for evc in ev["cells"]:
            c = evc["cell"]
            actual = upscale_crop(c.mask, target_h=110, pad=8)
            timgs = []
            for cd in evc["cands"][:2]:
                tim = render_template_png(matcher.entries[cd["idx"]], matcher.masks[cd["idx"]], out_size=120)
                timgs.append(tim)
            tile = _render_cell_tile(evc, actual, timgs, tile_w, tile_h)
            # 每格单独小图（供 AI 逐格放大查看；只存 CHECK/FAIL 及每行前若干，避免文件爆炸）
            need_review = evc["status"] != "OK"
            if need_review:
                review_tiles.append(tile)
            if keep_cells and (need_review or len(ev["cells"]) <= 24):
                p = os.path.join(review_dir, "L%02d_c%02d_%s.png" % (li + 1, c.index + 1, evc["status"]))
                tile.save(p)

    if all_line_strips:
        wmax = max(s.width for s in all_line_strips)
        hsum = sum(s.height for s in all_line_strips) + 8 * (len(all_line_strips) + 1)
        sheet = Image.new("RGB", (wmax + 16, hsum), (240, 240, 240))
        y = 8
        for s in all_line_strips:
            sheet.paste(s, (8, y))
            y += s.height + 8
        sheet.save(os.path.join(lines_dir, "_all_lines.png"))

    if review_tiles:
        cols = 3
        rows = (len(review_tiles) + cols - 1) // cols
        tw = max(t.width for t in review_tiles)
        th = max(t.height for t in review_tiles)
        sheet = Image.new("RGB", (cols * (tw + 10) + 10, rows * (th + 10) + 10), (235, 235, 235))
        for i, t in enumerate(review_tiles):
            r, c = divmod(i, cols)
            sheet.paste(t, (10 + c * (tw + 10), 10 + r * (th + 10)))
        sheet.save(os.path.join(review_dir, "_needs_review.png"))


# ----------------------------------------------------------------------------
# slice 子命令：只切分，不解码（供 AI 逐片查看 / 手动框选）
# ----------------------------------------------------------------------------
def cmd_slice(args, meta, matcher):
    pil = load_rgb(args.image)
    W, H = pil.size
    stem = os.path.splitext(os.path.basename(args.image))[0]
    out_dir = args.out or os.path.join(os.getcwd(), "wuwa_out", stem + "_slice")
    os.makedirs(out_dir, exist_ok=True)
    report = {"image": os.path.abspath(args.image), "image_size": [W, H], "mode": args.mode, "attribution": ATTRIBUTION}

    if args.mode == "grid" or args.cols or args.rows:
        cols = args.cols or 2
        rows = args.rows or 2
        # 1) 全图坐标网格（原始像素坐标；2x 放大便于看清）
        step = args.step or _nice_step(max(W, H) / 12.0)
        scale = 2 if max(W, H) <= 2000 else 1
        g = pil.resize((W * scale, H * scale), Image.LANCZOS).convert("RGB")
        dr = ImageDraw.Draw(g)
        f = pil_label_font(14)
        for x in range(0, W + 1, step):
            dr.line([(x * scale, 0), (x * scale, H * scale)], fill=(255, 60, 60), width=1)
            dr.text((x * scale + 3, 3), str(x), font=f, fill=(255, 255, 0))
        for y in range(0, H + 1, step):
            dr.line([(0, y * scale), (W * scale, y * scale)], fill=(60, 160, 255), width=1)
            dr.text((3, y * scale + 3), str(y), font=f, fill=(0, 255, 255))
        grid_path = os.path.join(out_dir, "grid_overlay.png")
        g.save(grid_path)
        report["grid"] = {"step": step, "scale": scale, "path": grid_path}
        # 2) 分块切片（带重叠），每块放大到约 1200px 宽
        ov = 0.08
        tiles = []
        for r in range(rows):
            for c in range(cols):
                x0 = max(0, int(W * (c / cols - ov / cols)))
                x1 = min(W, int(W * ((c + 1) / cols + ov / cols)))
                y0 = max(0, int(H * (r / rows - ov / rows)))
                y1 = min(H, int(H * ((r + 1) / rows + ov / rows)))
                tile = pil.crop((x0, y0, x1, y1))
                sc = max(1.0, min(3.0, 1200.0 / max(1, tile.width)))
                tile_up = tile.resize((int(tile.width * sc), int(tile.height * sc)), Image.LANCZOS)
                dr = ImageDraw.Draw(tile_up)
                dr.rectangle([0, 0, tile_up.width - 1, 36], fill=(255, 255, 255))
                dr.text((8, 6), "tile r%d c%d  origin=(%d,%d)  size=(%d,%d)  x range %d..%d, y range %d..%d" % (
                    r + 1, c + 1, x0, y0, x1 - x0, y1 - y0, x0, x1, y0, y1), font=pil_label_font(16), fill=(0, 0, 0))
                p = os.path.join(out_dir, "tile_r%d_c%d_x%d_y%d.png" % (r + 1, c + 1, x0, y0))
                tile_up.save(p)
                tiles.append(p)
        report["tiles"] = tiles
        report["hint"] = "查看 tile 图片后用原始像素坐标给出 --boxes \"x,y,w,h;...\" 或 --roi x,y,w,h"
        with open(os.path.join(out_dir, "slice.json"), "w", encoding="utf-8") as fjson:
            json.dump(report, fjson, ensure_ascii=False, indent=1)
        print("已生成网格与分块切片：%s" % out_dir)
        for p in [grid_path] + tiles:
            print("  " + p)
        return 0

    # auto 切片：按行切分
    ink, info = ink_mask_from_image(pil, roi=None, prep=args.prep, thr_scale=args.thr_scale)
    mask_bool = ink > 0.30
    lines = find_lines(mask_bool)
    lines_dir = os.path.join(out_dir, "lines")
    os.makedirs(lines_dir, exist_ok=True)
    report["preprocess"] = info
    report["lines"] = []
    strips = []
    for li, ln in enumerate(lines):
        pad = 10
        x0 = max(0, ln["x0"] - pad); x1 = min(W - 1, ln["x1"] + pad)
        y0 = max(0, ln["y0"] - pad); y1 = min(H - 1, ln["y1"] + pad)
        crop = pil.crop((x0, y0, x1 + 1, y1 + 1))
        sc = max(1, min(5, int(round(1100.0 / max(1, crop.width)))))
        up = crop.resize((crop.width * sc, crop.height * sc), Image.LANCZOS)
        canvas = Image.new("RGB", (up.width, up.height + 34), (255, 255, 255))
        canvas.paste(up, (0, 34))
        dr = ImageDraw.Draw(canvas)
        dr.text((6, 6), "L%d  origin=(%d,%d)  size=(%d,%d)  x %d..%d  y %d..%d  (scale %dx)" % (
            li + 1, x0, y0, x1 - x0 + 1, y1 - y0 + 1, x0, x1, y0, y1, sc), font=pil_label_font(15), fill=(0, 0, 0))
        p = os.path.join(lines_dir, "line_%02d.png" % (li + 1))
        canvas.save(p)
        strips.append(canvas)
        report["lines"].append({"line": li + 1, "bbox": [x0, y0, x1 - x0 + 1, y1 - y0 + 1], "file": p, "scale": sc})
    if strips:
        wmax = max(s.width for s in strips)
        hsum = sum(s.height for s in strips) + 8 * (len(strips) + 1)
        sheet = Image.new("RGB", (wmax + 16, hsum), (235, 235, 235))
        y = 8
        for s in strips:
            sheet.paste(s, (8, y)); y += s.height + 8
        sheet.save(os.path.join(out_dir, "_all_lines.png"))
    with open(os.path.join(out_dir, "slice.json"), "w", encoding="utf-8") as fjson:
        json.dump(report, fjson, ensure_ascii=False, indent=1)
    print("已切分图像：%s（共 %d 行）" % (out_dir, len(lines)))
    for l in report["lines"]:
        print("  line %02d bbox=%s -> %s" % (l["line"], l["bbox"], l["file"]))
    if info.get("complex_bg"):
        print("  ! 背景可能不均匀（complex_bg=true）。若自动切片不理想，请用 --mode grid 生成坐标网格与分块切片，再以 --boxes 手动指定字形。")
    return 0


def _nice_step(raw):
    raw = max(10.0, raw)
    exp = math.floor(math.log10(raw))
    base = raw / (10 ** exp)
    for m in (1, 2, 2.5, 5, 10):
        if base <= m:
            return int(round(m * (10 ** exp)))
    return int(round(10 ** (exp + 1)))


# ----------------------------------------------------------------------------
# reference 子命令：生成对照图
# ----------------------------------------------------------------------------
def cmd_reference(args, meta, matcher):
    out_dir = args.out or REF_DIR
    os.makedirs(out_dir, exist_ok=True)
    font_order = [f["id"] for f in meta["fonts"]]
    if args.font:
        font_order = [resolve_font_id(meta, args.font)]
    made = []
    for fid in font_order:
        fdef = find_font(meta, fid)
        entries = [(i, e) for i, e in enumerate(matcher.entries) if e["font"] == fid]
        cols = 10
        cell_w, cell_h = 128, 128
        lab_h = 34
        title_h = 86
        rows = (len(entries) + cols - 1) // cols
        W = cols * cell_w + 20
        H = title_h + rows * (cell_h + lab_h) + 30
        im = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.text((14, 10), "%s  %s" % (fdef["name"], fdef["en"]), font=pil_label_font(24), fill=(10, 10, 10))
        dr.text((14, 42), "上：现实文字（转换后应输出的字符）  下：鸣潮字形（来源字体：%s）" % fdef["file"], font=pil_label_font(14), fill=(90, 90, 90))
        dr.text((14, 62), "对照表来源：《鸣潮百科》灰机wiki 文字对照表 https://wuwa.huijiwiki.com/p/830 ｜ 转换器 https://wuwa.huijiwiki.com/p/13817", font=pil_label_font(12), fill=(120, 120, 120))
        for k, (gi, e) in enumerate(entries):
            r, c = divmod(k, cols)
            x = 10 + c * cell_w
            y = title_h + r * (cell_h + lab_h)
            tmask = matcher.masks[gi]
            glyph_im = render_template_png(e, tmask, out_size=104)
            im.paste(glyph_im, (x + 12, y + 6))
            dr.rectangle([x + 4, y + 0, x + cell_w - 4, y + cell_h], outline=(225, 225, 225))
            dr.text((x + 8, y + 8), e["label"], font=pil_label_font(22), fill=(200, 30, 30))
            dr.text((x + 10, y + cell_h + 4), "→ 输出「%s」" % e["label"], font=pil_label_font(13), fill=(30, 30, 30))
        p = os.path.join(out_dir, "ref_%s.png" % fid)
        im.save(p)
        made.append(p)

    # 概览图：每个字体一行，写该字体字符集内的示例词，方便快速辨认字体系统
    sample_map = {
        "solaris": "WUTHERING WAVES 2026",
        "ragunna": "RAGUNNA CARNEVALE",
        "septimont": "SEPTIMONT GLORY",
        "lahai-roi": "LAHAI ROI 2026",
        "federation": "HARMOWAY MEDICAL",
        "digitaltube": "0123456789",
        "oldfont": "WUTHERING WAVES",
        "rribbon": "Carlotta Shorekeeper",
    }
    row_h = 110
    W2 = 1500
    H2 = 70 + row_h * len(font_order) + 20
    ov = Image.new("RGB", (W2, H2), (255, 255, 255))
    dr = ImageDraw.Draw(ov)
    dr.text((16, 12), "《鸣潮》8 套字体系统速览（同一串文字在各字体下的鸣潮字形）", font=pil_label_font(24), fill=(10, 10, 10))
    dr.text((16, 46), "来源：《鸣潮百科》灰机wiki https://wuwa.huijiwiki.com/p/830 、https://wuwa.huijiwiki.com/p/13817", font=pil_label_font(13), fill=(120, 120, 120))
    for ri, fid in enumerate(font_order):
        fdef = find_font(meta, fid)
        y = 76 + ri * row_h
        dr.text((16, y + 6), fdef["name"], font=pil_label_font(22), fill=(10, 10, 10))
        dr.text((16, y + 38), fdef["en"], font=pil_label_font(13), fill=(110, 110, 110))
        dr.text((16, y + 58), fdef["wiki_charset"], font=pil_label_font(12), fill=(120, 120, 120))
        fpath = os.path.join(FONT_DIR, fdef["file"])
        try:
            fnt = ImageFont.truetype(fpath, 58)
            txt = sample_map.get(fid, "WUTHERING WAVES")
            dr.text((360, y + 24), txt, font=fnt, fill=(0, 0, 0))
        except Exception as ex:
            dr.text((360, y + 30), "render error: %s" % ex, font=pil_label_font(14), fill=(200, 0, 0))
        dr.line([(12, y + row_h - 2), (W2 - 12, y + row_h - 2)], fill=(230, 230, 230))
    ovp = os.path.join(out_dir, "overview.png")
    ov.save(ovp)
    made.append(ovp)
    print("已生成对照图：")
    for p in made:
        print("  " + p)
    return 0


# ----------------------------------------------------------------------------
# verify 子命令：回读校验（给定字体与文字，与截图逐字比对）
# ----------------------------------------------------------------------------
def cmd_verify(args, meta, matcher):
    fid = resolve_font_id(meta, args.font)
    if not fid:
        raise SystemExit("verify 需要 --font 指定字体 id")
    fdef = find_font(meta, fid)
    pil = load_rgb(args.image)
    roi = None
    if args.roi:
        parts = [int(float(v)) for v in args.roi.replace("，", ",").split(",")]
        roi = tuple(parts)
    ink, info = ink_mask_from_image(pil, roi=roi, prep=args.prep, thr_scale=args.thr_scale)
    mask_bool = ink > 0.30
    lines = find_lines(mask_bool)
    claimed = args.text
    # 规范化声称的文字用于比对
    def canon(s):
        s = s.replace("\u00a0", " ")
        return "".join(ch for ch in s if not ch.isspace())

    results = []
    for ln in lines:
        band = ink[ln["y0"]:ln["y1"] + 1, :]
        ctx = _LineCtx(band, ln["y0"])
        cells = _dp_segment_line(matcher, ctx, font=fid, min_seg=0.82, pen=0.86)
        if cells is None:
            cells = _dp_segment_line(matcher, ctx, font=fid, min_seg=0.74, pen=0.78)
        if cells is not None:
            cells, _ = _apply_ligature_rules(matcher, cells, band, ln["y0"], fid)
        else:
            cells, _fh, _ln = segment_line_into_cells(matcher, band, ln["y0"], merge_pass=True)
        if not cells:
            continue
        for i, c in enumerate(cells):
            c.index = i
        ev = evaluate_line(matcher, cells, ln["y1"] - ln["y0"] + 1, forced_font=fid, font_hint=fid)
        results.append(ev)
    decoded = "".join("".join(ev["text"].split()) for ev in results)
    target = canon(claimed)
    ok = decoded == target
    print("=" * 78)
    print("回读校验（verify）  字体：%s（%s）" % (fdef["name"], fid))
    print(ATTRIBUTION)
    print("=" * 78)
    print("声称文字：%s" % claimed)
    print("识别文字：%s" % "".join(ev["text"] for ev in results))
    print("比对结果：%s" % ("一致 ✔" if ok else "不一致 ✘"))
    if not ok:
        # 逐位对比
        n = max(len(target), len(decoded))
        diffs = []
        for i in range(n):
            a = target[i] if i < len(target) else "∅"
            b = decoded[i] if i < len(decoded) else "∅"
            if a != b:
                diffs.append((i + 1, a, b))
        print("差异位置（1-based）：", diffs[:40])
    for li, ev in enumerate(results):
        print("  行%d 字体=%s 状态=%s 文本=%s  字体评分=%s" % (li + 1, ev["font_name"], ev["status"], ev["text"], ev["font_scores"]))
    return 0 if ok else 2


# ----------------------------------------------------------------------------
# encode 子命令：现实文字 → 鸣潮字形（正向生成 / 反向于 OCR 识别）
# ----------------------------------------------------------------------------
def _parse_color(value, default_rgba):
    """解析 #rgb / #rrggbb / #rrggbbaa / 常用颜色名 / transparent，返回 RGBA 元组。"""
    if value is None or value == "":
        return default_rgba
    v = value.strip().lower()
    named = {
        "white": (255, 255, 255, 255), "black": (0, 0, 0, 255),
        "transparent": (0, 0, 0, 0), "red": (220, 40, 40, 255),
    }
    if v in named:
        return named[v]
    if v.startswith("#"):
        h = v[1:]
        try:
            if len(h) == 3:
                return tuple(int(c * 2, 16) for c in h) + (255,)
            if len(h) == 6:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
            if len(h) == 8:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
        except ValueError:
            pass
    raise SystemExit("无法解析颜色值：%s（可用 #rrggbb、#rrggbbaa、white/black/transparent）" % value)


def _rgba_to_hex(rgba):
    return "#%02x%02x%02x" % (rgba[0], rgba[1], rgba[2])


def _normalize_encode_text(text, fdef):
    """把用户输入的现实文字按该字体规范归一化（大小写/变体别名），返回 (规范文本, 提示列表)。"""
    fid = fdef["id"]
    keep_case = bool(fdef.get("keep_case", False))
    overrides = fdef.get("overrides", {})
    out, notes = [], []
    changed_upper = False
    alt_h = False
    for ch in text:
        if ch == "\r":
            continue
        if ch == "\n":
            out.append(ch)
            continue
        if ch == "\t":
            out.append(" ")
            continue
        c = ch
        if fid == "ragunna" and ch == "h":
            # 拉古那花体小写 h 是 H 的第二种（花体）写法
            c = "h"
            alt_h = True
        elif ch in overrides:
            c = overrides[ch]
        elif (not keep_case) and ch.isascii() and ch.isalpha() and ch.islower():
            c = ch.upper()
            if c != ch:
                changed_upper = True
        if c != ch:
            notes.append("输入 %r 按字体规范写作 %r" % (ch, c)) if len(notes) < 2 else None
        out.append(c)
    norm = "".join(out)
    tip = []
    if changed_upper:
        tip.append("该字体规范以大写字母呈现，小写英文字母已转为大写（黎那汐塔丝带体除外，它保留大小写）")
    if alt_h:
        tip.append("输入含小写 h：按拉古那花体规则使用了 H 的第二种（花体）写法，对应现实文字仍是 H")
    if fid == "lahai-roi" and ("𝑋" in norm or "𝑥" in norm):
        tip.append("𝑋 为拉海洛文字的数学变量 x 写法（与拉丁字母 X 字形不同）")
    if fid == "solaris" and "." in norm:
        tip.append("索拉里斯通用体的句点 . 字形为两个并排小点（与连续逗号 ,, 同形）")
    return norm, tip


def _encode_layout(tt, cmap, size, lines, pad, spacing, line_height, asc, desc):
    """按字体度量计算每行的逐字 x 位置与 SVG/PNG 共用的画布尺寸。"""
    upm = tt["head"].unitsPerEm
    k = float(size) / float(upm)
    line_h = int(round(size * line_height))
    rows = []
    max_w = 0.0
    for line in lines:
        x = float(pad)
        items = []
        for ch in line:
            if ch == " ":
                # 空格：不绘制墨迹，只前进（部分字体如黎那汐塔丝带体没有空格字形）
                sp_g = cmap.get(32)
                sp_adv = float(tt["hmtx"][sp_g][0]) * k if sp_g is not None else size * 0.34
                items.append((ch, "__SPACE__", x))
                x += sp_adv + spacing
                continue
            gname = cmap.get(ord(ch))
            if gname is None:
                items.append((ch, None, x))
                x += size * 0.6 + spacing
            else:
                adv = float(tt["hmtx"][gname][0]) * k
                items.append((ch, gname, x))
                x += adv + spacing
        w = x - spacing if items else float(pad)
        max_w = max(max_w, w + pad)
        rows.append(items)
    width = int(math.ceil(max(max_w, pad * 2 + 10)))
    height = int(math.ceil(pad * 2 + (len(lines) - 1) * line_h + asc + desc))
    return rows, width, height, line_h, k


def _write_encode_svg(path, fdef, rows, width, height, pad, size, line_h, asc, fg_hex, bg_rgba, spacing, missing_chars):
    from fontTools.ttLib import TTFont
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    from xml.sax.saxutils import escape

    tt = TTFont(os.path.join(FONT_DIR, fdef["file"]))
    gs = tt.getGlyphSet()
    upm = tt["head"].unitsPerEm
    k = float(size) / float(upm)
    parts = []
    parts.append('<?xml version="1.0" encoding="UTF-8"?>')
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (width, height, width, height))
    parts.append("<title>%s（鸣潮文字）</title>" % escape(fdef["name"]))
    if bg_rgba is not None and bg_rgba[3] > 0:
        op = "" if bg_rgba[3] == 255 else ' fill-opacity="%.3f"' % (bg_rgba[3] / 255.0)
        parts.append('<rect x="0" y="0" width="%d" height="%d" fill="%s"%s/>' % (width, height, _rgba_to_hex(bg_rgba), op))
    for ri, items in enumerate(rows):
        baseline = pad + asc + ri * line_h
        for ch, gname, x in items:
            if gname == "__SPACE__":
                continue
            if gname is None:
                # 不支持的字符：红色虚线框占位
                parts.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="none" stroke="#d22" stroke-width="2" stroke-dasharray="5,4"/>' % (
                    x + 2, baseline - asc * 0.72, size * 0.5, size * 0.66))
                continue
            pen = SVGPathPen(gs)
            tpen = TransformPen(pen, (k, 0, 0, -k, x, baseline))
            gs[gname].draw(tpen)
            d = pen.getCommands()
            if d:
                parts.append('<path d="%s" fill="%s"/>' % (d, fg_hex))
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path


def cmd_encode(args, meta, matcher):
    """现实文字 → 鸣潮字形（正向生成；与 decode 的逆认识别方向相反）。"""
    from fontTools.ttLib import TTFont

    fid = resolve_font_id(meta, args.font or "solaris")
    if not fid:
        raise SystemExit("encode 需要 --font 指定字体 id（auto 不适用于生成）")
    fdef = find_font(meta, fid)
    font_path = os.path.join(FONT_DIR, fdef["file"])
    raw_text = args.text if args.text is not None else " ".join(args.texts or [])
    if not raw_text.strip():
        raise SystemExit("encode 需要提供要生成的现实文字，例如：encode \"WUTHERING WAVES\" --font solaris")
    raw_text = raw_text.replace("\\n", "\n")
    norm_text, tips = _normalize_encode_text(raw_text, fdef)

    tt = TTFont(font_path)
    cmap = tt.getBestCmap()
    allowed = set(chr(cp) for cp in cmap.keys())
    missing = []
    for line in norm_text.split("\n"):
        for ch in line:
            if ch != " " and ch not in allowed and ch not in missing:
                missing.append(ch)
    if missing and not args.allow_missing:
        print("错误：所选字体「%s」（%s）不包含以下字符：%s" % (fdef["name"], fdef["en"], " ".join(missing)))
        print("可选处理：换用支持这些字符的字体；或删除/替换这些字符；或加 --allow-missing 用红框占位生成。")
        print("各字体字符集见：python scripts/wuwa_font.py info 及 references/mapping.md")
        return 2

    size = int(args.size)
    pad = int(args.pad)
    spacing = float(args.spacing)
    line_height = float(args.line_height)
    fg = _parse_color(args.fg, (255, 255, 255, 255))
    bg = _parse_color(args.bg, (20, 24, 33, 255))
    transparent_bg = bg[3] == 0

    f_pil = ImageFont.truetype(font_path, size)
    asc, desc = f_pil.getmetrics()
    lines = norm_text.split("\n")
    rows, width, height, line_h, k = _encode_layout(tt, cmap, size, lines, pad, spacing, line_height, asc, desc)

    # 输出路径
    fmt = args.format
    out_arg = args.out
    if out_arg:
        base, ext = os.path.splitext(out_arg)
        if ext.lower() in (".png", ".svg"):
            if ext.lower() == ".png" and fmt == "svg":
                fmt = "both"
            elif ext.lower() == ".svg" and fmt == "png":
                fmt = "both"
            out_base = base
        else:
            out_base = out_arg
    else:
        import hashlib as _hl
        h8 = _hl.sha1((fid + "|" + norm_text + "|" + str(size)).encode("utf-8")).hexdigest()[:8]
        out_base = os.path.join(os.getcwd(), "wuwa_out", "encode", "encode_%s_%s" % (fid, h8))
    out_dir = os.path.dirname(os.path.abspath(out_base))
    os.makedirs(out_dir, exist_ok=True)

    png_path = svg_path = None
    if fmt in ("png", "both"):
        png_path = out_base + ".png"
        img = Image.new("RGBA", (width, height), bg)
        draw = ImageDraw.Draw(img)
        for ri, items in enumerate(rows):
            y_top = pad + ri * line_h
            baseline = y_top + asc
            for ch, gname, x in items:
                if gname == "__SPACE__":
                    continue
                if gname is None:
                    draw.rectangle([x + 2, baseline - asc * 0.72, x + 2 + size * 0.5, baseline - asc * 0.72 + size * 0.66], outline=(220, 40, 40, 255), width=2)
                    continue
                draw.text((x, y_top), ch, font=f_pil, fill=fg)
        img.save(png_path, "PNG")
    if fmt in ("svg", "both"):
        svg_path = out_base + ".svg"
        _write_encode_svg(svg_path, fdef, rows, width, height, pad, size, line_h, asc,
                          _rgba_to_hex(fg), bg if not transparent_bg else None, spacing, missing)

    print("=" * 72)
    print("现实文字 → 鸣潮字形（encode 正向生成）")
    print("字体：%s（%s，id=%s）" % (fdef["name"], fdef["en"], fid))
    print("原文：%s" % raw_text)
    if norm_text != raw_text:
        print("按字体规范归一化后：%s" % norm_text)
    for t in tips:
        print("· " + t)
    if missing:
        print("· 不支持的字符（已用红色虚线框占位）：%s" % " ".join(missing))
    print("输出（%d×%d px，%d 行，字号 %d）：" % (width, height, len(lines), size))
    if png_path:
        print("  PNG：%s" % os.path.abspath(png_path))
    if svg_path:
        print("  SVG（纯矢量路径，无需字体）：%s" % os.path.abspath(svg_path))
    print("提示：想交互式排版（混排多字体/调字距行距颜色/软键盘/全部字符对照表导出）可直接用本地离线转换器：")
    print("      %s" % os.path.join(ASSETS_DIR, "offline", "鸣潮文字转换器_离线版.html"))
    print("      也可把生成的 PNG 再交给 decode 做一次回读校验（现实文字 → 鸣潮字形 → 现实文字）。")
    return 0


# ----------------------------------------------------------------------------
# info 子命令
# ----------------------------------------------------------------------------
def cmd_info(args, meta, matcher):
    print("《鸣潮》字体识别与转写（wuwa-font-ocr）· 支持双向：decode（鸣潮字形→现实文字）与 encode（现实文字→鸣潮字形）")
    print(ATTRIBUTION)
    print("备用转换器：%s" % meta["source"]["converter_backup"])
    print("字体考据分类：%s" % meta["source"]["category_page"])
    print("-" * 78)
    for f in meta["fonts"]:
        n = len(matcher.font_idx.get(f["id"], []))
        print("· %-8s %s（%s）  字形模板 %d 个" % (f["id"], f["name"], f["en"], n))
        print("    wiki：%s" % f["wiki_desc"])
        print("    字符集：%s" % f["wiki_charset"])
        for nt in f.get("notes", []):
            print("    注：%s" % nt)
    print("-" * 78)
    print("暂无对照关系（无法转换，遇到时只能如实说明）：")
    for x in meta.get("not_mapped", []):
        print("· %s：%s" % (x["name"], x["note"]))
    print("-" * 78)
    offline_dir = os.path.join(ASSETS_DIR, "offline")
    print("本地已有离线资源（用户想安装字体 / 要转换器 / 要对照表时直接告知路径；缺失则运行 scripts/install_offline_assets.py）：")
    if os.path.isdir(offline_dir):
        for fn, desc in (
            ("鸣潮文字转换器_离线版.html", "离线版转换器（单文件、字体内嵌、无需联网，浏览器直接打开）"),
            ("鸣潮字体包.zip", "鸣潮字体包（解压后双击 一键安装.bat 安装到系统；一键卸载.bat 卸载）"),
            ("对照表", "对照表图片目录（全部白底/透明、8 张分字体白底、全字体预览）"),
            ("manifest.json", "资源清单（路径/大小/sha256/来源）"),
        ):
            p = os.path.join(offline_dir, fn)
            if os.path.exists(p):
                print("  · %s  —— %s" % (p, desc))
    else:
        print("  （尚未初始化，请运行：python %s）" % os.path.join(SCRIPTS_DIR, "install_offline_assets.py"))
    return 0


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="《鸣潮》字体系统识别与现实文字转换（对照表来源：《鸣潮百科》灰机wiki https://wuwa.huijiwiki.com/p/830 、https://wuwa.huijiwiki.com/p/13817）")
    parser.add_argument("--rebuild-templates", action="store_true", help="强制从字体重新构建模板缓存")
    sub = parser.add_subparsers(dest="cmd")

    p_info = sub.add_parser("info", help="列出自体系统、字符集、来源与注意事项")
    p_ref = sub.add_parser("reference", help="生成 8 套字体的对照图（现实文字 ↔ 鸣潮字形）")
    p_ref.add_argument("--out", default=None)
    p_ref.add_argument("--font", default=None)

    p_slice = sub.add_parser("slice", help="把截图切分为行/块/坐标网格，供逐片查看或用 --boxes 手动框选")
    p_slice.add_argument("image")
    p_slice.add_argument("--out", default=None)
    p_slice.add_argument("--mode", choices=["auto", "grid"], default="auto")
    p_slice.add_argument("--cols", type=int, default=0)
    p_slice.add_argument("--rows", type=int, default=0)
    p_slice.add_argument("--step", type=int, default=0)
    p_slice.add_argument("--prep", choices=["flat", "adaptive"], default="flat")
    p_slice.add_argument("--thr-scale", type=float, default=1.0)

    p_dec = sub.add_parser("decode", help="识别字体系统并转写为现实文字")
    p_dec.add_argument("image")
    p_dec.add_argument("--out", default=None)
    p_dec.add_argument("--font", default="auto", help="auto 或字体 id：solaris/ragunna/septimont/lahai-roi/federation/digitaltube/oldfont/rribbon")
    p_dec.add_argument("--roi", nargs="*", default=None, help="限定区域 x,y,w,h（可多个）")
    p_dec.add_argument("--boxes", nargs="*", default=None, help="手动字形框 \"x,y,w,h;x,y,w,h\"（原始像素坐标，每框一个字形）")
    p_dec.add_argument("--prep", choices=["flat", "adaptive"], default="flat")
    p_dec.add_argument("--thr-scale", type=float, default=1.0)
    p_dec.add_argument("--topk", type=int, default=5)
    p_dec.add_argument("--scale", type=float, default=1.0, help="先对图像整体放大（如 2）再处理；--roi/--boxes 仍按原图坐标填写")

    p_ver = sub.add_parser("verify", help="回读校验：给定字体与声称文字，与截图逐字比对")
    p_ver.add_argument("image")
    p_ver.add_argument("--font", required=True)
    p_ver.add_argument("--text", required=True)
    p_ver.add_argument("--roi", default=None)
    p_ver.add_argument("--prep", choices=["flat", "adaptive"], default="flat")
    p_ver.add_argument("--thr-scale", type=float, default=1.0)

    p_enc = sub.add_parser("encode", help="现实文字 → 鸣潮字形（生成 PNG/SVG；与 decode 的识别方向相反）")
    p_enc.add_argument("text", nargs="?", default=None, help="要生成的现实文字（支持用 \\n 换行）")
    p_enc.add_argument("texts", nargs="*", default=None, help="（备用）若 text 未写出可拼在这里")
    p_enc.add_argument("--font", default="solaris", help="字体 id：solaris/ragunna/septimont/lahai-roi/federation/digitaltube/oldfont/rribbon")
    p_enc.add_argument("--out", default=None, help="输出路径（不含扩展名，或 .png/.svg）")
    p_enc.add_argument("--format", choices=["png", "svg", "both"], default="png")
    p_enc.add_argument("--size", type=int, default=72, help="字号 px（默认 72）")
    p_enc.add_argument("--fg", default="#ffffff", help="文字颜色（#rrggbb，默认 #ffffff）")
    p_enc.add_argument("--bg", default="#141821", help="背景颜色（#rrggbb / transparent，默认 #141821）")
    p_enc.add_argument("--pad", type=int, default=40, help="四周留白 px（默认 40）")
    p_enc.add_argument("--spacing", type=float, default=0.0, help="额外字间距 px（默认 0）")
    p_enc.add_argument("--line-height", type=float, default=1.45, help="多行行高倍数（默认 1.45）")
    p_enc.add_argument("--allow-missing", action="store_true", help="字体不支持的字符用红色虚线框占位而不是报错")

    args = parser.parse_args()
    meta = load_meta()
    if args.cmd == "info":
        entries, masks = build_templates(meta, force=args.rebuild_templates)
        matcher = Matcher(entries, masks)
        return cmd_info(args, meta, matcher)
    entries, masks = build_templates(meta, force=args.rebuild_templates)
    matcher = Matcher(entries, masks)
    if args.cmd == "reference":
        return cmd_reference(args, meta, matcher)
    if args.cmd == "slice":
        return cmd_slice(args, meta, matcher)
    if args.cmd == "decode":
        return decode_image(args, meta, matcher)
    if args.cmd == "verify":
        return cmd_verify(args, meta, matcher)
    if args.cmd == "encode":
        return cmd_encode(args, meta, matcher)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
