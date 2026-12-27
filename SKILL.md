---
name: "wuwa-font-ocr"
description: "识别《鸣潮》截图中的 7 套文字系统（索拉里斯通用体/拉古那花体/七丘文字/拉海洛文字/联邦文字/数码管/旧体）并转写为现实文字（内置 Route 2.5 轻量 ONNX 字体路由器 + 专精识别器，输出校准字符格网 Top-3 候选与 wuwa_prob，支持倾斜/透视、微缩字与游戏 HUD 过滤）；也支持正向生成鸣潮字形与离线资源调用。用户发《鸣潮》文字截图求翻译、或要求正向生成鸣潮文字时调用。"
---

# 《鸣潮》文字识别与双向转换（wuwa-font-ocr v2.0.1 · Route 2.5）

支持 7 套《鸣潮百科》文字：`solaris`（索拉里斯通用体）、`ragunna`（拉古那花体）、`septimont`（七丘文字）、`lahai-roi`（拉海洛文字）、`federation`（联邦文字）、`digitaltube`（鸣潮数码管）、`oldfont`（鸣潮旧体）。

---

## 0. 首次安装与本地离线资源

- 首次安装或 `assets/offline/manifest.json` 缺失时，运行一次离线资源初始化（可选 `--offline`）：
  ```powershell
  python "<skill目录>/scripts/install_offline_assets.py"
  ```
- 完整 OCR 依赖安装：`pip install -r "<skill目录>/requirements.txt"`（若当前环境仅装了基础依赖 `pillow/numpy/scipy/fonttools`，可直接回退 `scripts/wuwa_font.py`）。
- 用户索要字体包、离线转换器或对照表图片时，**直接告知本地已有路径**：`assets/offline/鸣潮文字转换器_离线版.html`、`assets/offline/鸣潮字体包.zip`、`assets/offline/对照表/`、`assets/reference/`。

---

## 1. 标准识别命令（优先 Route 2.5 神经 OCR）

**不要先网格切片或盯着整图硬猜。**若用户已明确指定文字类型（如“这是联邦文字”或“拉海洛文字”），传 `--font <id>` 锁定专家模型；否则使用 `--font auto`（默认开启文档级多行字体软投票 `--font-vote auto` 与微缩字/斜体救援）：

```powershell
python "<skill目录>/scripts/route2_ocr.py" decode "<IMAGE>" --out "<OUT_DIR>" --font auto
```

常用参数：
- `--font auto|solaris|ragunna|septimont|lahai-roi|federation|digitaltube|oldfont`
- `--detect auto|ocr|none`（手动裁净的水平单行图可用 `none`）
- `--filter-ui auto|off`、`--font-vote auto|off`、`--micro-text auto|on|off`、`--split-paragraphs auto|on|off`、`--save-debug`（自动兼容竖排正立灯牌与 ±90° 旋转竖字）

stdout 直接输出每行字体判定、`wuwa_prob`、`raw_text` 与低置信位 `Top-3` 候选（如 `pos4:[G:0.54/J:0.41/I:0.03]`），完整字符格网（Character Lattice）见 `<OUT_DIR>/report.json`。

> **环境降级回退**：若环境未安装 `onnxruntime` / `rapidocr-onnxruntime` 或 `models/` 缺失，依次回退 `scripts/route1_ocr.py decode`（仅需 RapidOCR）或 `scripts/wuwa_font.py decode`（纯零模型模板匹配）。

---

## 2. 分级视觉复核（严控 Token 与误判）

1. **全部 `OK`（且 `wuwa_prob >= 0.50`）**：仅查看 `<OUT_DIR>/lines/_all_lines.png` 一次核对切分与空格，直接输出结果。
2. **含 `CHECK` / `FAIL` 但 `wuwa_prob >= 0.50`**：查看 `lines/_all_lines.png` 与 `review/_needs_review.png`（必要时按需读取 `references/mapping.md` 与 `assets/reference/ref_<font>.png`），按第 4 节双栏格式输出。
3. **`EMPTY` 或 `wuwa_prob < 0.50`**：先看 `overlay.png` 确认是否普通 UI、暂无对照伪文字或极小漏检；确为漏检的合法鸣潮文字，再回退 `scripts/wuwa_font.py slice --mode grid` 配合裁剪图或 `--detect none` 重跑。

---

## 3. 正向生成（现实文字 → 鸣潮字形）与闭环校验

- **生成 PNG / 纯矢量 SVG**：
  ```powershell
  python "<skill目录>/scripts/wuwa_font.py" encode "TEXT" --font <id> --format both --out "<PATH>"
  ```
- **闭环像素对照校验**：
  ```powershell
  python "<skill目录>/scripts/wuwa_font.py" verify "<IMAGE>" --font <id> --text "TEXT"
  ```

---

## 4. 安全推断与禁猜红线

- **禁猜红线（`wuwa_prob < 0.50` / `EMPTY` / 暂无对照伪文字）**：**严禁编造或猜词！**遇到瑝珑、稷廷、隧者/隧群、几何方块、苇原文字或不可辨认低置信行，按 `references/mapping.md` 如实拒答，并附《鸣潮百科》对照表/转换器/考据页与在线 OCR 工具链接供用户核对。
- **有条件安全推断（`wuwa_prob >= 0.50` 且多数字符稳固，仅少数位 `prob < 0.85`）**：允许基于低置信位的 `top3` 候选（或经 `_all_lines.png` 核实的近形字；不确定专有名词可查 `references/mapping.md` 中的专名库）给出上下文推断，**必须分两行清晰呈现**：
  1. **OCR 逐字直读**：如实保留原字符并标注低置信位候选（例：`DAN[G:54%/J:41%]IN`）。
  2. **上下文推断**：说明第几位结合何语境从 `top3` 中选了哪个字（例：`DANJIN` — 第 4 位从 Top-3 `G/J` 选 `J`）。
- **来源提示规则**：全 `OK` 时默认不复述来源声明；存在 `CHECK`/`FAIL`/拒答或用户询问来源时，按 `references/mapping.md` 附官方链接。
