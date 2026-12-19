#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出《鸣潮》文字对照表图片（现实文字与鸣潮字形对照）。

数据来源：《鸣潮百科》灰机wiki 文字对照表 https://wuwa.huijiwiki.com/p/830 与文字转换器 https://wuwa.huijiwiki.com/p/13817 ；
字体文件来自 WuWaFontConverter（本 skill WuWaFontOCR-skill 的姊妹项目，《鸣潮百科》协作组作品）的 fonts/ 目录（随《鸣潮字体包》分发）。

用法：
  python export_compare_tables.py [--out DIR]
由 install_offline_assets.py 自动调用。
"""
from __future__ import annotations

import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import wuwa_font as W  # noqa: E402

DEFAULT_OUT = os.path.join(W.ASSETS_DIR, "offline", "对照表")

HUE = {
    "solaris": (47, 111, 143),
    "ragunna": (140, 47, 79),
    "septimont": (138, 90, 18),
    "lahai-roi": (74, 74, 138),
    "federation": (90, 63, 122),
    "digitaltube": (63, 107, 58),
    "oldfont": (122, 74, 47),
    "rribbon": (47, 107, 102),
}

INK = (26, 26, 24)
INK_SOFT = (110, 107, 99)
LINE = (214, 210, 200)
CARD_BORDER = (224, 220, 212)

CARD_W, CARD_H = 96, 106
GLYPH_H = 74
GAP = 10
COLS = 10
MARGIN = 22
SECTION_HEAD = 46
SECTION_GAP = 18


def _display_label(entry) -> str:
    if entry.get("variant"):
        return entry["ch"] + "*"
    return entry["ch"]


def _fonts_for_table(meta, matcher):
    """按 fonts.json 顺序返回 [(fdef, [entries...])]，只保留《鸣潮百科》对照表内的字符。"""
    out = []
    for fdef in meta["fonts"]:
        fid = fdef["id"]
        ents = [
            e for e in matcher.entries
            if e["font"] == fid and e.get("in_wiki_table", True)
        ]
        out.append((fdef, ents))
    return out


def _render_glyph(font_path, raw_ch, box_w, box_h, transparent=False):
    """把 raw_ch 在字体里的字形渲染到 box_w×box_h 白色/透明底小图（居中、裁剪到墨迹外接框再等比缩放）。"""
    probe_size = 180
    f = ImageFont.truetype(font_path, probe_size)
    tmp = Image.new("L", (probe_size * 4, probe_size * 4), 0)
    ImageDraw.Draw(tmp).text((probe_size, probe_size), raw_ch, font=f, fill=255)
    bbox = tmp.getbbox()
    if bbox is None:
        return Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    glyph = tmp.crop(bbox)
    gw, gh = glyph.size
    pad = 6
    scale = min((box_w - 2 * pad) / float(gw), (box_h - 2 * pad) / float(gh))
    nw, nh = max(1, int(round(gw * scale))), max(1, int(round(gh * scale)))
    glyph = glyph.resize((nw, nh), Image.LANCZOS)
    # 黑色字形 + alpha
    rgba = Image.new("RGBA", (nw, nh), (INK[0], INK[1], INK[2], 0))
    rgba.putalpha(glyph)
    out = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    out.alpha_composite(rgba, ((box_w - nw) // 2, (box_h - nh) // 2))
    return out


def _draw_section(draw, img, y, fdef, entries, cols, x0, width, transparent):
    fid = fdef["id"]
    hue = HUE.get(fid, (80, 80, 80))
    label_font = W.cjk_font(20)
    small_font = W.cjk_font(12)
    count_font = W.cjk_font(14)
    char_font = W.cjk_font(18)
    # 头部
    draw.rectangle([x0, y + 8, x0 + 6, y + 34], fill=hue + (255,) if transparent else hue)
    draw.text((x0 + 14, y + 4), fdef["name"], font=label_font, fill=INK)
    tw = draw.textlength(fdef["name"], font=label_font)
    draw.text((x0 + 14 + tw + 10, y + 12), fdef["en"], font=small_font, fill=INK_SOFT)
    cnt = "%d 字符" % len(entries)
    cw = draw.textlength(cnt, font=count_font)
    draw.text((x0 + width - cw, y + 10), cnt, font=count_font, fill=INK_SOFT)
    draw.line([(x0, y + 40), (x0 + width, y + 40)], fill=LINE, width=1)
    y += SECTION_HEAD
    font_path = os.path.join(W.FONT_DIR, fdef["file"])
    rows = (len(entries) + cols - 1) // cols
    for k, e in enumerate(entries):
        r, c = divmod(k, cols)
        x = x0 + c * (CARD_W + GAP)
        cy = y + r * (CARD_H + GAP)
        if not transparent:
            draw.rounded_rectangle([x, cy, x + CARD_W - 1, cy + CARD_H - 1], radius=6, fill=(255, 255, 255), outline=CARD_BORDER, width=1)
        else:
            draw.rounded_rectangle([x, cy, x + CARD_W - 1, cy + CARD_H - 1], radius=6, outline=CARD_BORDER + (255,), width=1)
        glyph = _render_glyph(font_path, e["raw"], CARD_W - 8, GLYPH_H, transparent=transparent)
        img.alpha_composite(glyph, (x + 4, cy + 4)) if img.mode == "RGBA" else img.paste(glyph, (x + 4, cy + 4), glyph)
        lab = _display_label(e)
        lw = draw.textlength(lab, font=char_font)
        draw.text((x + (CARD_W - lw) / 2.0, cy + GLYPH_H + 2), lab, font=char_font, fill=INK)
    y += rows * (CARD_H + GAP)
    return y + SECTION_GAP


def _fit_text(draw, xy, text, size, max_width, fill):
    """按可用宽度自动缩小字号绘制单行文字，避免溢出画布。"""
    f = W.cjk_font(size)
    while size > 8 and draw.textlength(text, font=f) > max_width:
        size -= 1
        f = W.cjk_font(size)
    draw.text(xy, text, font=f, fill=fill)
    return size


HEADER_LINES = [
    "共 {n_chars} 字符 · {n_fonts} 套字体 ｜ 卡片上方为鸣潮字形，下方为对应的现实文字；带 * 者为同一现实文字的另一种写法（如拉古那花体 H 的变体、拉海洛数学变量 x）",
    "对照表与转换规则来源：《鸣潮百科》灰机wiki「文字对照表」https://wuwa.huijiwiki.com/p/830 、「文字转换器」https://wuwa.huijiwiki.com/p/13817",
    "本 skill（WuWaFontOCR-skill）是 WuWaFontConverter 的姊妹项目（同为《鸣潮百科》协作组作品）；离线转换器与字体来自 WuWaFontConverter（镜像 gitee.com/fisher4124/WuWaFontConverter）",
    "备注：七丘文字没有 J、Z 写法；黎那汐塔丝带体保留大小写（Aa–Zz）；索拉里斯通用体句点 . 的字形为两个并排小点；其它说明见 references/mapping.md",
]


def _draw_header(draw, width, total_chars, n_fonts, x0, y):
    title_font = W.cjk_font(26)
    _fit_text(draw, (x0, y), "鸣潮文字对照表（现实文字与鸣潮字形对照）", 26, width - 2 * x0, INK)
    y += 40
    for tpl in HEADER_LINES:
        t = tpl.format(n_chars=total_chars, n_fonts=n_fonts)
        _fit_text(draw, (x0, y), t, 13, width - 2 * x0, INK_SOFT)
        y += 21
    return y + 14


def export_sheet(meta, matcher, out_path, transparent=False, only_font=None):
    sections = _fonts_for_table(meta, matcher)
    if only_font:
        sections = [(f, e) for f, e in sections if f["id"] == only_font]
    total_chars = sum(len(e) for _, e in sections)
    cols = COLS
    width = MARGIN * 2 + cols * CARD_W + (cols - 1) * GAP
    # 预估高度（头部：标题 40 + 4 行说明 * 21 + 14）
    y = MARGIN
    head_h = 40 + 21 * len(HEADER_LINES) + 14
    height = y + head_h
    for fdef, ents in sections:
        rows = (len(ents) + cols - 1) // cols
        height += SECTION_HEAD + rows * (CARD_H + GAP) + SECTION_GAP
    height += 54  # footer
    mode = "RGBA" if transparent else "RGB"
    bg = (0, 0, 0, 0) if transparent else (255, 255, 255)
    img = Image.new(mode, (width, height), bg)
    draw = ImageDraw.Draw(img)
    y = _draw_header(draw, width, total_chars, len(sections), MARGIN, y)
    for fdef, ents in sections:
        y = _draw_section(draw, img, y, fdef, ents, cols, MARGIN, width - 2 * MARGIN, transparent)
    draw.line([(MARGIN, height - 44), (width - MARGIN, height - 44)], fill=LINE, width=1)
    _fit_text(draw, (MARGIN, height - 36), "《鸣潮百科》灰机wiki · https://wuwa.huijiwiki.com/ ｜ 本 skill（WuWaFontOCR-skill）是 WuWaFontConverter 的姊妹项目；离线转换器与字体来自 WuWaFontConverter（《鸣潮百科》协作组 WuWaPedia，镜像 gitee.com/fisher4124/WuWaFontConverter）", 12, width - 2 * MARGIN, INK_SOFT)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if transparent:
        img.save(out_path, "PNG")
    else:
        img.convert("RGB").save(out_path, "PNG")
    return out_path, width, height


def export_all(out_dir=None, only_font=None):
    """生成全部对照表图片，返回生成的文件路径列表。"""
    out_dir = out_dir or DEFAULT_OUT
    meta = W.load_meta()
    entries, masks = W.build_templates(meta)
    matcher = W.Matcher(entries, masks)
    made = []
    if only_font:
        fdef = W.find_font(meta, only_font)
        p, _, _ = export_sheet(meta, matcher, os.path.join(out_dir, "对照表_%s_%s_白底.png" % (fdef["id"], fdef["name"])), transparent=False, only_font=only_font)
        made.append(p)
        return made
    p, _, _ = export_sheet(meta, matcher, os.path.join(out_dir, "对照表_全部_白底.png"), transparent=False)
    made.append(p)
    p, _, _ = export_sheet(meta, matcher, os.path.join(out_dir, "对照表_全部_透明.png"), transparent=True)
    made.append(p)
    for fdef in meta["fonts"]:
        p, _, _ = export_sheet(meta, matcher, os.path.join(out_dir, "对照表_%s_%s_白底.png" % (fdef["id"], fdef["name"])), transparent=False, only_font=fdef["id"])
        made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser(description="导出《鸣潮》文字对照表图片（现实文字 ↔ 鸣潮字形）")
    ap.add_argument("--out", default=None, help="输出目录（默认 assets/offline/对照表）")
    ap.add_argument("--font", default=None, help="只导出某一套字体（id）")
    args = ap.parse_args()
    made = export_all(args.out, args.font)
    print("已导出对照表图片：")
    for p in made:
        print("  %s (%d bytes)" % (p, os.path.getsize(p)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
