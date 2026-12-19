#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安装 / 初始化本 skill 的离线资源（用户安装 skill 时先执行一次）。

会做一遍：
  1. 从 WuWaPedia/WuWaFontConverter 的 GitHub Pages 部署页保存「离线版 HTML」到
     assets/offline/鸣潮文字转换器_离线版.html（单文件、字体内嵌 base64、无需联网即可用）；
     联网失败时保留包内自带副本。
  2. 校验 / 更新 7 个字体文件（GitHub raw → Gitee 镜像 raw → 包内自带副本）。
  3. 重建《鸣潮字体包.zip》（7 个 ttf + 一键安装.bat + 一键卸载.bat + 说明.txt），
     即 WuWaFontConverter 页面中「安装字体包」按钮生成的同款压缩包。
  4. 导出《鸣潮文字对照表》图片（全部白底 / 全部透明 / 各字体白底 / 全字体预览）。
  5. 写入 assets/offline/manifest.json 资源清单。

用法：
  python install_offline_assets.py            # 安装/首次使用：联网时尝试更新，离线自动用包内副本
  python install_offline_assets.py --offline  # 完全离线：只用包内副本重建字体包/对照表/清单
  python install_offline_assets.py --refresh  # 强制重新下载离线 HTML 与字体
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(SCRIPTS_DIR)
ASSETS_DIR = os.path.join(SKILL_DIR, "assets")
FONT_DIR = os.path.join(ASSETS_DIR, "fonts")
OFFLINE_DIR = os.path.join(ASSETS_DIR, "offline")
TABLE_DIR = os.path.join(OFFLINE_DIR, "对照表")
REF_DIR = os.path.join(ASSETS_DIR, "reference")
META_PATH = os.path.join(ASSETS_DIR, "fonts.json")
MANIFEST_PATH = os.path.join(OFFLINE_DIR, "manifest.json")
HTML_PATH = os.path.join(OFFLINE_DIR, "鸣潮文字转换器_离线版.html")
FONT_PACK_PATH = os.path.join(OFFLINE_DIR, "鸣潮字体包.zip")

SOURCES = {
    "wiki_collab_org": "《鸣潮百科》协作组",
    "wiki_collab_github": "https://github.com/WuWaPedia/",
    "skill_repo": "https://github.com/WuWaPedia/WuWaFontOCR-skill",
    "sister_project": "WuWaFontOCR-skill 是 WuWaFontConverter 的姊妹项目（同为《鸣潮百科》协作组作品）",
    "repo_github": "https://github.com/WuWaPedia/WuWaFontConverter",
    "repo_gitee": "https://gitee.com/fisher4124/WuWaFontConverter",
    "online_github_pages": "https://wuwapedia.github.io/WuWaFontConverter/",
    "wiki_mapping_table": "https://wuwa.huijiwiki.com/p/830",
    "wiki_converter": "https://wuwa.huijiwiki.com/p/13817",
    "wiki_font_category": "https://wuwa.huijiwiki.com/p/1382",
}
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

# 字体 → 安装到系统时的内部文件名 / 注册名（与 WuWaFontConverter 的 bundle/bat.ts 一致）
INSTALL_ASCII = {
    "solaris": "Solaris",
    "ragunna": "Ragunna",
    "septimont": "Septimont",
    "lahai-roi": "LahaiRoi",
    "federation": "Federation",
    "digitaltube": "DigitalTube",
    "oldfont": "OldFont",
}

FONT_README = "\r\n".join([
    "鸣潮字体包安装说明",
    "",
    "【安装】",
    "双击「一键安装.bat」即可安装全部字体，",
    "安装完之后需要重新打开Word、PS等软件才能在字体列表中看到。",
    "",
    "【字体名称】",
    "索拉里斯通用体：WuWa Solaris Universal",
    "拉古那花体：WuWa Ragunna Decorated",
    "七丘文字：WuWa Septimont Digital",
    "拉海洛文字：WuWa Lahai-Roi Regular",
    "联邦文字：WuWa Federation",
    "鸣潮数码管：WuWa Digital Tube",
    "鸣潮旧体：WW Old Font",
    "",
    "【卸载】",
    "双击「一键卸载.bat」即可卸载全部字体。",
    "",
])


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout=25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _is_valid_html(b: bytes) -> bool:
    if len(b) < 120000:
        return False
    try:
        s = b.decode("utf-8")
    except Exception:
        return False
    return ("鸣潮文字转换器" in s) and ("<script" in s) and ("data:font/ttf;base64," in s)


def _js_skip_string(s: str, i: int) -> int:
    """i 指向 JS 字符串起始引号，返回字符串结束后的下标。"""
    q = s[i]
    i += 1
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == q:
            return i + 1
        i += 1
    raise ValueError("unterminated string")


def _js_object_end(s: str, obj_start: int) -> int:
    """obj_start 指向 '{'，返回配对 '}' 之后的下标。"""
    depth = 0
    i = obj_start
    n = len(s)
    while i < n:
        c = s[i]
        if c in "\"'`":
            i = _js_skip_string(s, i)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unterminated object")


def _js_key_entry_span(s: str, key_start: int):
    """key_start 指向键的起始引号，返回该 "key":"value" 条目（含相邻逗号）的 (start, end)。"""
    j = s.find(":", key_start)
    if j < 0:
        raise ValueError("key without colon")
    j += 1
    while j < len(s) and s[j] in " \t\r\n":
        j += 1
    if j >= len(s) or s[j] not in "\"'`":
        raise ValueError("value is not string")
    end = _js_skip_string(s, j)
    start = key_start
    if end < len(s) and s[end] == ",":
        end += 1
    elif start > 0 and s[start - 1] == ",":
        start -= 1
    return start, end


def filter_offline_html(data: bytes, meta: dict) -> bytes:
    """按 fonts.json 白名单过滤离线版 HTML，只保留当前字体列表内的元数据、内嵌字体与说明行。"""
    import re
    s = data.decode("utf-8")
    allowed_ids = {f.get("wiki_class") or ("font-" + f["id"]) for f in meta["fonts"]}
    allowed_files = {f["file"] for f in meta["fonts"]}
    allowed_names = {f["name"] for f in meta["fonts"]} | {f["en"] for f in meta["fonts"]}

    # 1) 字体元数据对象 {id:"font-XXX",...}
    pat_obj = re.compile(r'\{id:"(font-[^"]+)"')
    removals = []
    for m in pat_obj.finditer(s):
        if m.group(1) not in allowed_ids:
            start = m.start()
            end = _js_object_end(s, start)
            if end < len(s) and s[end] == ",":
                end += 1
            elif start > 0 and s[start - 1] == ",":
                start -= 1
            removals.append((start, end))
    for start, end in reversed(removals):
        s = s[:start] + s[end:]

    # 2) 内嵌 base64 字体条目 "../../../fonts/xxx.ttf":"data:..."
    pat_key = re.compile(r'"((?:\.\./)+fonts/([^"]+))":')
    removals = []
    for m in pat_key.finditer(s):
        if m.group(2) not in allowed_files:
            removals.append(_js_key_entry_span(s, m.start()))
    for start, end in reversed(removals):
        s = s[:start] + s[end:]

    # 3) 说明.txt 里的字体名称行
    pat_line = re.compile(r'([\u4e00-\u9fff]{2,12})：((?:WuWa|WW) [^\\\r\n]{1,40})\\r\\n')

    def _keep_line(m):
        return m.group(0) if (m.group(1).strip() in allowed_names and m.group(2).strip() in allowed_names) else ""

    s = pat_line.sub(_keep_line, s)

    # 4) 校验：HTML 中出现的字体必须都在白名单内
    ids_left = {m.group(1) for m in pat_obj.finditer(s)}
    files_left = {m.group(2) for m in pat_key.finditer(s)}
    if not ids_left.issubset(allowed_ids) or not files_left.issubset(allowed_files):
        raise ValueError("unexpected font entries remain in html")
    return s.encode("utf-8")


def _is_valid_ttf(b: bytes) -> bool:
    return len(b) > 4000 and b[:4] in (b"\x00\x01\x00\x00", b"true", b"ttcf", b"OTTO")


# ---------------------------------------------------------------------------
# 1) 离线 HTML
# ---------------------------------------------------------------------------
def ensure_offline_html(refresh: bool, offline: bool, log, meta):
    os.makedirs(OFFLINE_DIR, exist_ok=True)
    have = os.path.exists(HTML_PATH) and os.path.getsize(HTML_PATH) > 120000
    if offline:
        log.append("离线模式：使用包内自带离线 HTML" if have else "离线模式：包内缺少离线 HTML")
        return have, False
    urls = [
        "https://wuwapedia.github.io/WuWaFontConverter/index.html",
        "https://wuwapedia.github.io/WuWaFontConverter/",
    ]
    fetched = None
    online = False
    for u in urls:
        try:
            b = http_get(u, timeout=30)
            if _is_valid_html(b):
                try:
                    b = filter_offline_html(b, meta)
                except Exception as e:
                    log.append("HTML 内容清理失败：%s（%s）" % (u, e))
                    continue
                if _is_valid_html(b):
                    fetched = b
                    online = True
                    break
            log.append("HTML 下载内容校验不通过：%s" % u)
        except Exception as e:
            log.append("HTML 下载失败：%s（%s）" % (u, type(e).__name__))
    if fetched is None:
        log.append("无法联网获取离线 HTML，使用包内自带副本" if have else "无法联网获取离线 HTML，且包内没有副本")
        return have, False
    old = open(HTML_PATH, "rb").read() if os.path.exists(HTML_PATH) else b""
    if refresh or fetched != old:
        tmp = HTML_PATH + ".tmp"
        with open(tmp, "wb") as f:
            f.write(fetched)
        os.replace(tmp, HTML_PATH)
        log.append("已更新离线 HTML（%d 字节，来源：GitHub Pages 部署页）" % len(fetched))
    else:
        log.append("离线 HTML 已是最新（%d 字节）" % len(fetched))
    return True, online


# ---------------------------------------------------------------------------
# 2) 字体文件
# ---------------------------------------------------------------------------
def ensure_fonts(meta, online: bool, refresh: bool, offline: bool, log):
    os.makedirs(FONT_DIR, exist_ok=True)
    changed = []
    for fdef in meta["fonts"]:
        path = os.path.join(FONT_DIR, fdef["file"])
        local = open(path, "rb").read() if os.path.exists(path) else b""
        if local and _is_valid_ttf(local) and (offline or not online):
            continue
        if offline or not online:
            if not local:
                log.append("缺少字体文件且离线：%s" % fdef["file"])
            continue
        quoted = urllib.parse.quote(fdef["file"])
        cands = [
            "https://raw.githubusercontent.com/WuWaPedia/WuWaFontConverter/main/fonts/" + quoted,
            "https://gitee.com/fisher4124/WuWaFontConverter/raw/main/fonts/" + quoted,
        ]
        data = None
        for u in cands:
            try:
                b = http_get(u, timeout=10)
                if _is_valid_ttf(b):
                    data = b
                    break
            except Exception:
                continue
        if data is None:
            continue
        if data != local:
            with open(path, "wb") as f:
                f.write(data)
            changed.append(fdef["id"])
            log.append("字体已更新：%s（%s）" % (fdef["file"], fdef["id"]))
    if changed:
        log.append("字体有更新，重建字形模板缓存：%d 个字体" % len(changed))
        try:
            r = subprocess.run([sys.executable, os.path.join(SCRIPTS_DIR, "wuwa_font.py"), "--rebuild-templates", "info"],
                               cwd=SKILL_DIR, capture_output=True, text=True, encoding="utf-8", timeout=300)
            if r.returncode != 0:
                log.append("警告：模板重建失败（将使用旧缓存）：%s" % (r.stderr or r.stdout)[-300:])
        except Exception as e:
            log.append("警告：模板重建异常：%s" % e)
    return changed


# ---------------------------------------------------------------------------
# 3) 鸣潮字体包.zip（与 WuWaFontConverter「安装字体包」同款）
# ---------------------------------------------------------------------------
def _installer_bat(meta):
    lines = [
        "@echo off",
        "setlocal",
        'set "FD=%LOCALAPPDATA%\\Microsoft\\Windows\\Fonts"',
        'if not exist "%FD%" mkdir "%FD%" >nul 2>&1',
        'set "B64=%TEMP%\\ww_font_%RANDOM%.b64"',
        'set "RK=HKCU\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Fonts"',
        "echo Installing Wuthering Waves fonts for the current user...",
    ]
    for fdef in meta["fonts"]:
        fid = fdef["id"]
        ascii_name = INSTALL_ASCII[fid]
        install_name = "WuWa" + ascii_name
        data = open(os.path.join(FONT_DIR, fdef["file"]), "rb").read()
        b64 = base64.b64encode(data).decode("ascii")
        lines.append('del /q "%FD%\\' + install_name + '.ttf" >nul 2>&1')
        first = True
        for i in range(0, len(b64), 1000):
            lines.append(('> ' if first else '>>') + '"%B64%" echo ' + b64[i:i + 1000])
            first = False
        lines.append('certutil -decode "%B64%" "%FD%\\' + install_name + '.ttf" >nul')
        lines.append('reg add "%RK%" /v "WuWa ' + ascii_name + ' (TrueType)" /t REG_SZ /d "%FD%\\' + install_name + '.ttf" /f >nul')
    lines += [
        'del /q "%B64%" >nul 2>&1',
        "echo Done. Reopen other apps, then the fonts are ready.",
        "echo.",
        "pause",
    ]
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def _uninstaller_bat(meta):
    lines = [
        "@echo off",
        "setlocal",
        'set "FD=%LOCALAPPDATA%\\Microsoft\\Windows\\Fonts"',
        'set "RK=HKCU\\Software\\Microsoft\\Windows NT\\CurrentVersion\\Fonts"',
        "echo Uninstalling Wuthering Waves fonts for the current user...",
    ]
    for fdef in meta["fonts"]:
        ascii_name = INSTALL_ASCII[fdef["id"]]
        install_name = "WuWa" + ascii_name
        lines.append('del /q "%FD%\\' + install_name + '.ttf" >nul 2>&1')
        lines.append('reg delete "%RK%" /v "WuWa ' + ascii_name + ' (TrueType)" /f >nul 2>&1')
    lines += [
        "echo Done. Reopen other apps to refresh the font list.",
        "echo.",
        "pause",
    ]
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def build_font_pack(meta, log):
    os.makedirs(OFFLINE_DIR, exist_ok=True)
    tmp = FONT_PACK_PATH + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for fdef in meta["fonts"]:
            z.write(os.path.join(FONT_DIR, fdef["file"]), fdef["file"])
        z.writestr("一键安装.bat", _installer_bat(meta))
        z.writestr("一键卸载.bat", _uninstaller_bat(meta))
        z.writestr("说明.txt", b"\xef\xbb\xbf" + FONT_README.encode("utf-8"))
    os.replace(tmp, FONT_PACK_PATH)
    with zipfile.ZipFile(FONT_PACK_PATH) as z:
        names = z.namelist()
        bad = z.testzip()
    log.append("已重建《鸣潮字体包.zip》（%d 个文件，%d 字节）" % (len(names), os.path.getsize(FONT_PACK_PATH)))
    if bad:
        raise RuntimeError("字体包 zip 校验失败：%s" % bad)
    return names


# ---------------------------------------------------------------------------
# 4) 对照表图片
# ---------------------------------------------------------------------------
def export_tables(log):
    os.makedirs(TABLE_DIR, exist_ok=True)
    import export_compare_tables as E
    made = E.export_all(TABLE_DIR)
    # 全字体预览图（复用 reference/overview.png）
    overview = os.path.join(REF_DIR, "overview.png")
    if not os.path.exists(overview):
        try:
            subprocess.run([sys.executable, os.path.join(SCRIPTS_DIR, "wuwa_font.py"), "reference"],
                           cwd=SKILL_DIR, capture_output=True, timeout=180)
        except Exception:
            pass
    if os.path.exists(overview):
        shutil.copyfile(overview, os.path.join(TABLE_DIR, "全字体预览.png"))
    log.append("已导出对照表图片：%d 张（%s）" % (len(made) + (1 if os.path.exists(overview) else 0), TABLE_DIR))
    return made


# ---------------------------------------------------------------------------
# 5) manifest.json
# ---------------------------------------------------------------------------
def write_manifest(meta, meta_info, log, mode):
    os.makedirs(OFFLINE_DIR, exist_ok=True)
    files = []
    for root, _dirs, fnames in os.walk(OFFLINE_DIR):
        for fn in sorted(fnames):
            if fn == "manifest.json":
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, SKILL_DIR).replace("\\", "/")
            files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
    fonts = []
    for fdef in meta["fonts"]:
        p = os.path.join(FONT_DIR, fdef["file"])
        fonts.append({
            "id": fdef["id"], "name": fdef["name"], "en": fdef["en"], "file": fdef["file"],
            "path": os.path.relpath(p, SKILL_DIR).replace("\\", "/"),
            "bytes": os.path.getsize(p), "sha256": sha256_file(p),
            "installed_name": "WuWa " + INSTALL_ASCII[fdef["id"]],
        })
    html_info = {}
    if os.path.exists(HTML_PATH):
        html_info = {
            "path": os.path.relpath(HTML_PATH, SKILL_DIR).replace("\\", "/"),
            "bytes": os.path.getsize(HTML_PATH), "sha256": sha256_file(HTML_PATH),
            "title": "鸣潮文字转换器（离线版，单文件，字体内嵌）",
        }
    pack_info = {}
    if os.path.exists(FONT_PACK_PATH):
        try:
            with zipfile.ZipFile(FONT_PACK_PATH) as z:
                entries = z.namelist()
        except Exception:
            entries = []
        pack_info = {
            "path": os.path.relpath(FONT_PACK_PATH, SKILL_DIR).replace("\\", "/"),
            "bytes": os.path.getsize(FONT_PACK_PATH), "sha256": sha256_file(FONT_PACK_PATH),
            "entries": entries,
        }
    manifest = {
        "version": 1,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": mode,
        "sources": SOURCES,
        "offline_html": html_info,
        "fonts": fonts,
        "font_pack": pack_info,
        "table_dir": os.path.relpath(TABLE_DIR, SKILL_DIR).replace("\\", "/"),
        "files": files,
        "usage": {
            "offline_html": "用任意浏览器打开即可离线使用：输入现实文字实时得到鸣潮字形，支持导出 PNG/SVG 与字符对照表；页面自带「安装字体包」按钮。",
            "font_pack": "解压后双击「一键安装.bat」安装到当前 Windows 用户（重开 Word/PS 生效）；「一键卸载.bat」卸载。",
            "tables": "对照表图片可直接查看或发给用户；全部白底/透明 PNG、各字体白底 PNG、全字体预览。",
        },
        "log": log,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    return manifest


def main():
    ap = argparse.ArgumentParser(description="安装/初始化 wuwa-font-ocr 的离线资源（离线 HTML、对照表图片、鸣潮字体包）")
    ap.add_argument("--offline", action="store_true", help="不联网，仅使用包内自带副本")
    ap.add_argument("--refresh", action="store_true", help="强制重新下载离线 HTML / 字体")
    args = ap.parse_args()
    log = []
    if not os.path.exists(META_PATH):
        print("错误：找不到 %s" % META_PATH)
        return 1
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    html_ok, online = ensure_offline_html(args.refresh, args.offline, log, meta)
    ensure_fonts(meta, online, args.refresh, args.offline, log)
    try:
        pack_entries = build_font_pack(meta, log)
    except Exception as e:
        pack_entries = []
        log.append("字体包重建失败：%s" % e)
    try:
        export_tables(log)
    except Exception as e:
        log.append("对照表导出失败：%s" % e)
    mode = "offline" if args.offline else ("online" if online else "offline-fallback")
    manifest = write_manifest(meta, None, log, mode)

    print("=" * 72)
    print("wuwa-font-ocr 离线资源已就绪（%s）" % ("离线模式" if args.offline else ("联网更新" if online else "离线回退：使用包内副本")))
    print("=" * 72)
    for l in log:
        print("· " + l)
    print("-" * 72)
    print("本地已有资源（用户想安装字体 / 要转换器 / 要对照表时直接告知这些路径）：")
    if os.path.exists(HTML_PATH):
        print("1) 离线版转换器 HTML：%s" % HTML_PATH)
    if os.path.exists(TABLE_DIR):
        names = sorted(os.listdir(TABLE_DIR))
        print("2) 对照表图片目录：%s（%d 个文件）" % (TABLE_DIR, len(names)))
        for n in names:
            print("     - %s" % os.path.join(TABLE_DIR, n))
    if os.path.exists(FONT_PACK_PATH):
        print("3) 鸣潮字体包：%s（%d 字节，含：%s）" % (FONT_PACK_PATH, os.path.getsize(FONT_PACK_PATH), "、".join(manifest["font_pack"].get("entries", []))))
    print("4) 字体原文件目录：%s（%d 个 ttf）" % (FONT_DIR, len(meta["fonts"])))
    print("5) 资源清单：%s" % MANIFEST_PATH)
    print("-" * 72)
    print("上游：%s ｜ 镜像：%s" % (SOURCES["repo_github"], SOURCES["repo_gitee"]))
    return 0 if html_ok else 2


if __name__ == "__main__":
    sys.exit(main())
