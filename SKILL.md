---
name: "wuwa-font-ocr"
description: "识别《鸣潮》截图中的字体系统（索拉里斯通用体/拉古那花体/七丘文字/拉海洛文字/联邦文字/数码管/旧体/黎那汐塔丝带体）并转写为现实文字；对照表来自《鸣潮百科》灰机wiki。用户发《鸣潮》文字截图求翻译时调用。"
---

# 《鸣潮》字体识别与转写（wuwa-font-ocr）

支持**双向转换**：
- **识别（鸣潮字形 → 现实文字，`decode`）**：把用户发来的《鸣潮》截图里的「鸣潮字形」识别出属于哪一套文字系统，并逆向转写为现实文字（英文字母、数字、符号）。
- **生成（现实文字 → 鸣潮字形，`encode`）**：把现实文字用指定的一套鸣潮字体渲染出来（PNG / 纯矢量 SVG），即与识别相反方向；离线版转换器同样支持现实文字 → 鸣潮字形及 PNG/SVG/对照表导出。

> **来源信息（内部备案，默认不必在回答中复述）**
> 文字对照表与转换系统来自 **《鸣潮百科》灰机wiki（https://wuwa.huijiwiki.com/）**：
> - 文字对照表：https://wuwa.huijiwiki.com/p/830
> - 文字转换器：https://wuwa.huijiwiki.com/p/13817 （备用镜像：https://wuwapedia.github.io/WuWaFontConverter/ ）
> - 字体考据分类（含图片示例）：https://wuwa.huijiwiki.com/p/1382
>
> **输出规则**：不要每次都把来源声明/全部关于《鸣潮百科》的信息答出来，记住即可；当用户询问来源/依据、要求自行确认时，清楚回答上述来源与链接。**当识别失败或存疑时，必须把上面三个链接发给用户，推荐用户自行对照排查。**
>
> 本 skill 使用《鸣潮字体包》同源的 8 个 ttf 字体文件：既用于建立字形模板做**逆向识别**（鸣潮字形 → 现实文字，`decode`），也直接用于**正向生成**（现实文字 → 鸣潮字形，`encode`），规则与字符集均以《鸣潮百科》对照表为准。称呼上使用「鸣潮字体 / 鸣潮文字」及对应的确切文字系统名称（如索拉里斯通用体、拉古那花体、七丘文字、拉海洛文字、联邦文字、鸣潮数码管、鸣潮旧体、黎那汐塔丝带体），不要强调“游戏内”字体。

---

## 0. 安装初始化与本地离线资源（优先告知本地已有资源）

**素材来源**：本 skill 仓库为 **WuWaFontOCR-skill**（https://github.com/WuWaPedia/WuWaFontOCR-skill ），是 **WuWaFontConverter**（https://github.com/WuWaPedia/WuWaFontConverter ，Gitee 镜像：https://gitee.com/fisher4124/WuWaFontConverter ）的**姊妹项目**；两者均为《鸣潮百科》协作组（GitHub 组织 WuWaPedia：https://github.com/WuWaPedia/ ）作品。WuWaFontConverter 的 GitHub Pages 部署页：https://wuwapedia.github.io/WuWaFontConverter/ 。

### 0.1 安装本 skill 时先做一遍（必须）

当用户**安装本 skill**（首次解压使用、或 `assets/offline/manifest.json` / 离线资源缺失）时，先运行一次安装脚本：

```powershell
python "<skill目录>/scripts/install_offline_assets.py"
```

（`<skill目录>` 通常为 `.trae/skills/wuwa-font-ocr`；可选 `--offline` 只用包内自带副本、`--refresh` 强制从上游重新下载。）

脚本会把以下事情完整做一遍：
1. 从 GitHub Pages 部署页保存**离线版 HTML**（单文件、内嵌 8 套字体 base64、无需联网）到 `assets/offline/鸣潮文字转换器_离线版.html`；联网失败时自动保留包内自带副本。
2. 校验/更新 8 个字体文件（GitHub raw → Gitee 镜像 raw → 包内副本），有变化时重建字形模板缓存。
3. 重建**《鸣潮字体包.zip》**（8 个 ttf + `一键安装.bat` + `一键卸载.bat` + `说明.txt`，与转换器页面「安装字体包」按钮产物一致）。
4. 导出**对照表图片**到 `assets/offline/对照表/`（全部白底/透明 PNG、8 张分字体白底 PNG、全字体预览）。
5. 写入资源清单 `assets/offline/manifest.json`。

完成后，向用户简要汇报本地已备好的离线资源路径即可（无需展开来源声明）。

### 0.2 本地已有资源清单（用户提出相关需求时直接指出这些本地资源）

**只要用户提出「想安装字体 / 想要字体文件 / 想要转换器或离线网页 / 想自己输入文字生成鸣潮文字 / 想要对照表图片 / 想自己对照排查」等需求，先告诉用户 skill 里已经备好以下本地资源（给出完整路径），不要让用户自己去网上找：**

| 资源 | 本地路径（相对 skill 目录） | 用途与用法 |
|---|---|---|
| 离线版转换器 HTML | `assets/offline/鸣潮文字转换器_离线版.html` | 单文件、字体内嵌、**无需联网**；双击用任意浏览器打开。可现实文字 ↔ 鸣潮字形互转、切换 8 套字体、软键盘、调字号/字距/行距/字色/底色/对齐、导出 PNG/SVG、导出全部字符对照表；页面导出条右侧自带「安装字体包」按钮。来自 WuWaFontConverter（WuWaFontOCR-skill 的姊妹项目，《鸣潮百科》协作组作品）部署版 |
| 对照表图片 | `assets/offline/对照表/对照表_全部_白底.png`、`对照表_全部_透明.png`、`对照表_<id>_<中文名>_白底.png`（8 张）、`全字体预览.png` | 图片上方为鸣潮字形、下方为对应现实文字；可直接 Read 查看或发给用户 |
| 鸣潮字体包 | `assets/offline/鸣潮字体包.zip` | 解压后双击「一键安装.bat」即可安装到当前 Windows 用户（安装后需重开 Word/PS 等软件），「一键卸载.bat」卸载，字体列表见包内「说明.txt」；安装后的字体名：WuWa Solaris Universal / WuWa Ragunna Decorated / WuWa Septimont Digital / WuWa Lahai-Roi Regular / WuWa Federation / WuWa Digital Tube / WW Old Font / WuWa Rinascita Ribbon |
| 字体原文件 | `assets/fonts/*.ttf` | 8 个 ttf（与字体包内相同），可直接复制给用户 |
| 资源清单 | `assets/offline/manifest.json` | 记录各资源路径、大小、sha256、来源与生成时间 |

- 若上述文件缺失：先运行 `scripts/install_offline_assets.py` 补齐；若当前无法联网且包内也没有副本，再告知用户需要联网运行一次该脚本。
- 用户只要“路径/资源在哪”就回答路径与用法；用户要求代为解压、复制或运行安装脚本时再动手（涉及修改系统字体注册的操作——运行「一键安装.bat」——先向用户确认）。
- 额外参考（用户想自行核对时）：《鸣潮百科》灰机wiki 文字对照表 https://wuwa.huijiwiki.com/p/830 、文字转换器 https://wuwa.huijiwiki.com/p/13817 、字体考据分类 https://wuwa.huijiwiki.com/p/1382 。

---

## 1. 何时使用 / 不适用

**适用（两种方向都要满足）**：
- **识别方向**：用户发送《鸣潮》截图（或裁剪图）并希望知道其中鸣潮文字是哪套字体、对应什么现实文字。
- **生成方向（反向/逆向生成）**：用户想把自己的现实文字转成鸣潮文字 / 用某套鸣潮字体写出来 / 生成鸣潮字体的图片；或想“反向转换”（现实文字 → 鸣潮字形）——用 `encode` 直接生成 PNG/SVG；若用户需要交互式排版（混排多字体、调字距行距颜色、软键盘、导出全部字符对照表），同时告知本地离线版转换器 `assets/offline/鸣潮文字转换器_离线版.html`（同样支持现实文字 → 鸣潮字形与 PNG/SVG 导出）。
- 用户口语说“逆向/反向转换”时按上下文判断：若给的是截图/字形图 → `decode`（鸣潮字形→现实文字）；若给的是现实文字、想得到鸣潮文字 → `encode`（现实文字→鸣潮字形）。两种都已支持，必要时先一句话确认需求方向。

包括 8 套文字系统：

| id | 中文名 | 英文名 | 字符集（《鸣潮百科》对照表） | 识别要点 |
|---|---|---|---|---|
| `solaris` | 索拉里斯通用体 | WuWa Solaris Universal | A–Z、`, . : ; / ( ) [ ]`（35） | 最常见。几何笔画、中间常有断口。**句点 `.` 的字形是两个并排小点（像 `,,`）**；《鸣潮百科》注明部分文本用 `A` 的字形表示句号 |
| `ragunna` | 拉古那花体 | WuWa Ragunna Decorated | A–Z（27，H 有两种写法） | 华丽花体。大写 `H` 与小写 `h` 字形不同但都对应 H |
| `septimont` | 七丘文字 | WuWa Septimont Digital | A–Z 去掉 J、Z（24） | 粗方块镂空、字距极紧常贴近；**没有 J/Z 写法**（字体文件里 J/Z 与拉古那花体相同，是占位，不参与识别） |
| `lahai-roi` | 拉海洛文字 | WuWa Lahai-Roi Regular | 0–9、A–Z、`% .`、`Δ Θ Μ Π Σ Φ Ψ`、`∂`、`𝑋`（数学变量 x，47） | 方块拼字风格；注意 `X`（拉丁 X）与 `𝑋`（数学变量 x）是两种字形 |
| `federation` | 联邦文字 | WuWa Federation | A–Z、`.`（27） | 圆润曲线+断口；`W` 由小块+弯钩两块组成；`X` 像圆环、`O` 像带尾圆环，靠小尾巴区分 |
| `digitaltube` | 鸣潮数码管 | WuWa Digital Tube | 0–9（10） | 分段式数字管；`6/8`、`5/6`、`3/5` 等很接近，只能靠逐段差异区分 |
| `oldfont` | 鸣潮旧体 | WW Old Font | A–Z 及少量标点 `" ' , - . :` | 内测旧字体；无数字；《鸣潮百科》说明当前版本无音区/讨伐强敌等场景仍在使用（示例：WUTHERINGWAVES = WutheringWaves） |
| `rribbon` | 黎那汐塔丝带体 | WuWa Rinascita Ribbon | A–Z、a–z（52） | 丝带风装饰拉丁字母，保留大小写；`K/R`、`Q/O`、`N/H`、`B/R` 字形非常接近，需逐笔核对；《鸣潮百科》说明曾用于黎那汐塔角色首曝海报（如珂莱塔海报的 Carlotta） |

**不适用 / 必须拒答的情况**：
- 瑝珑文字、稷廷文字、隧者/隧群/辛吉勒姆机体文字、几何方块文字、苇原文字：《鸣潮百科》明确**暂无对照关系**，无法转写，只能如实说明。
- 普通现实文字（中文、英文等，非上述字体）或纯装饰图形：不是密码字体，直接说明即可。
- 手写体/连笔花体（如 3.8 PV 中莉莉的手写联邦文字）、强烈透视/弯曲/弧形排版、旋转文字、极低分辨率（字高 < 约 16px）或严重模糊遮挡：工具会给出低分（`FAIL`），**不得硬猜**；按第 5 节模板说明局限并建议提供更清晰的裁剪。

---

## 2. 运行环境与脚本

脚本：`.trae/skills/wuwa-font-ocr/scripts/wuwa_font.py`（下称 `<script>`，PowerShell 下用 `python "<script>" ...`）。
依赖：Python 3.9+、`pillow`、`numpy`、`scipy`、`fonttools`（缺失时：`pip install pillow numpy scipy fonttools`）。
资源：`assets/fonts/*.ttf`（8 个字体）、`assets/fonts.json`（字符集/规则/来源）、`assets/_cache/`（字形模板缓存，已预生成，可 `--rebuild-templates` 重建）、`assets/reference/`（对照图，已预生成）。

| 命令 | 作用 |
|---|---|
| `info` | 列出 8 套字体、字符集、注意事项、暂无对照的伪文字 |
| `reference [--font ID] [--out DIR]` | 重新生成对照图（`assets/reference/overview.png` 速览 + `ref_<id>.png` 逐字符对照） |
| `slice IMAGE [--mode auto\|grid] [--cols N --rows M] [--out DIR]` | **切分**：`auto` 按行输出放大线图 `lines/line_XX.png` 与 `_all_lines.png`；`grid` 输出带原始像素坐标的网格图 `grid_overlay.png` 与分块放大切片 `tile_r*_c*.png`（另见 `--step`） |
| `decode IMAGE [--out DIR] [--font auto\|ID] [--roi x,y,w,h ...] [--boxes "x,y,w,h;..."] [--prep flat\|adaptive] [--scale N]` | 识别字体并转写。输出 `report.json`、`overlay.png`、`lines/line_XX.png`（逐行放大+逐格标注）、`review/Lxx_cxx_<状态>.png` 与 `review/_needs_review.png`（待复核格：实际字形 vs 候选模板对照） |
| `verify IMAGE --font ID --text "TEXT" [--roi x,y,w,h]` | 回读校验：用指定字体识别并与声称文字逐字比对，输出 `一致 ✔ / 不一致 ✘` |
| `encode TEXT --font ID [--out PATH] [--format png\|svg\|both] [--size 72] [--fg #ffffff] [--bg #141821\|transparent] [--pad 40] [--spacing 0] [--line-height 1.45] [--allow-missing]` | **现实文字 → 鸣潮字形**（生成方向）：把现实文字按指定字体渲染为 PNG 与纯矢量路径 SVG（SVG 不依赖字体）。支持 `\n` 换行；默认输出到 `./wuwa_out/encode/encode_<font>_<hash>.png` |

`decode` 输出目录默认 `./wuwa_out/<图片名>/`（用户附件目录是只读的，不要往原图旁边写；可用 `--out` 指定）。

### 2.1 双向转换速查（识别 ↔ 生成）

| 方向 | 命令 | 输入 → 输出 | 备注 |
|---|---|---|---|
| 识别（逆向：鸣潮字形 → 现实文字） | `decode IMAGE` / `slice` / `verify` | 截图/图片 → 现实文字 + 置信度 + 复核图 | 本 skill 主流程（第 3、4 节） |
| 生成（正向：现实文字 → 鸣潮字形） | `encode "TEXT" --font <id>` 或离线版转换器 HTML | 现实文字 → 鸣潮字形 PNG/SVG | 见下 |

**`encode` 使用要点**：
- **字体必须明确指定**：`--font` 取 `solaris`（默认）/`ragunna`/`septimont`/`lahai-roi`/`federation`/`digitaltube`/`oldfont`/`rribbon`。用户没说字体时，先问用哪套，或默认 `solaris` 并说明可换。
- **输入规范化**（按字体规范，工具自动处理并在输出中提示）：除 `rribbon`（保留大小写）外，小写英文字母按规范转为大写；`ragunna` 输入小写 `h` 使用 H 的第二种花体写法（仍对应 H）；`lahai-roi` 拉丁 `x/X` 与数学变量 `𝑋` 是两种字形（要数学变量 x 请直接输入 `𝑋`）。
- **字体不含的字符会报错**（退出码 2 并列出字符），例如 `ragunna`/`septimont` 没有数字、`digitaltube` 只有数字、`septimont` 无 J/Z、`oldfont` 无数字；此时换字体/删改字符，或加 `--allow-missing` 用红色虚线框占位。
- **生成后建议回读校验**：`decode` 生成的 PNG（`python <script> decode out.png --out ...`）应为同一字体且文本一致（`OK`）；可把 `verify ... --font <id> --text "原文"` 作为闭环证据。
- 颜色/背景：`--fg`、`--bg`（`transparent` 为透明底）；多行用 `\n`；`--format both` 同时输出 PNG 与 SVG。
- **交互式/混排需求**：若用户想在网页里实时打字、混排多套字体、调字距行距字色底色对齐、导出全部字符对照表，直接推荐本地离线版转换器 `assets/offline/鸣潮文字转换器_离线版.html`（单文件无需联网，双击浏览器打开，支持现实文字 → 鸣潮字形与 PNG/SVG 导出；页面自带「安装字体包」按钮）。
坐标约定：`--roi` / `--boxes` 一律填**原图像素坐标**；加 `--scale` 时工具内部会自动换算。

**预处理模式**：`--prep flat`（默认，纯色/近纯色背景截图）；`--prep adaptive`（背景不均匀：渐变、光晕、照片、透视纸张、logo 等，用局部亮度估计）。
**放大**：文字很小（字高 < 18px）或细笔画时先加 `--scale 2` 或 `3`（LANCZOS 放大后再识别，可明显提高得分）。

---

## 3. 铁律：不能出错

工具给的是「逐字候选 + 分数 + 差距 + 状态」，**最终结论必须经过 AI 视觉复核**。严格执行：

1. **状态含义**（逐字，`report.json` 中 `cells[].status`）：
   - `OK`：同字体匹配分 ≥ 0.84 且与同字体次优不同字符的分差 ≥ 0.035。
   - `CHECK`：分数或分差偏低（0.72–0.84，或分差 < 0.035）。
   - `FAIL`：匹配分 < 0.72（可能不是标准字形/被遮挡/噪声/字体不对/太小太糊）。
   - 行状态取该行最差格；`overall_status` 取全图最差。`font_margin`（字体判定差距）< 0.025 表示字体判定存疑。
2. **可以下确定结论的条件**：目标行所有格 `OK`，且 `font_margin ≥ 0.03`。即便如此抽看 `lines/line_XX.png` 目视确认没有漏字/多字/错切分。
3. **遇到 `CHECK`**：必须 `Read` 该格复核图（`review/` 下）或整行线图，并与 `assets/reference/ref_<font>.png` 的对应模板并排比对；确认后才能写入正文，并保留工具给出的原始分数说明（如“自动置信度偏低但经人工核对确认”）。无法确认 → 标为存疑，不放确认文本里。
4. **遇到 `FAIL` 或 `font_margin < 0.025`**：**不得**把该行/该格当作已识别结论。先尝试补救：`slice --mode grid` / `tile` 看大图 → 用 `--roi` 裁出该行、或 `--boxes` 逐格给框、加 `--prep adaptive`、加 `--scale 2/3`。仍 `FAIL` → 明确说“该处无法可靠辨认”，列出可见信息与候选，绝不编造。
5. **禁止脑补**：不得仅凭英文通顺度把没看到的字母写进结果。语言上下文只能用于**已有同形候选之间**的二选一（例如低分辨率下 `O/D` 两可、Solaris 两小点可能是 `.,,`），且必须在说明中写明“依据上下文在同形候选中选择了 X，字形本身无法区分”。
6. **同形/特殊规则（均来自《鸣潮百科》对照表或字体文件事实，必须正确表述）**：
   - **索拉里斯 `solaris` 句点**：《鸣潮百科》对照表 `.` 字形 = 两个并排小点（单个小点才是 `,`）。工具会把紧邻成对的逗号状小点在合并后高分匹配 `.` 时合并为句点（`report.json` 的 `notes` 会写 `已按索拉里斯通用体规则把 N 对紧邻小点合并为句点`）。若原文真是连续两个逗号属于视觉同形歧义，需在说明中指出。
   - **索拉里斯句号写作 A**：《鸣潮百科》注明“在部分文本中句号‘.’被写为 A 的字形（原因不明）”，例如记忆宫殿文本。逐字映射应输出 `A`；只有当它位于句末且上下文明显是句号时，才可解读为 `.`，并注明这是《鸣潮百科》记载的特殊写法。
   - **拉古那花体 H**：`H` 与 `h`（另一个花体变体）都对应 H；工具标签显示 `H[H2]` 时转写为 `H`。
   - **拉海洛数学变量 x**：《鸣潮百科》对照表最后一格是 `𝑋`（用作公式未知数/自变量的小写 x 写法），与拉丁字母 `X` 字形不同；工具输出 `𝑋`。小写希腊字母 δ θ μ π σ φ ψ 与大写同形，统一输出大写 `Δ Θ Μ Π Σ Φ Ψ`。
   - **七丘文字无 J/Z**：不要输出包含 J/Z 的结论；若某字形看起来像拉古那花体的 J/Z，应判为拉古那花体。
   - **黎那汐塔丝带体**：保留大小写；`K↔R`、`Q↔O`、`N↔H`、`B↔R` 极易混淆，即使 `OK` 也建议对照复核图确认；`O` 为开口椭圆、`Q` 内部带斜线等细节见 `ref_rribbon.png`。
   - **字体文件的“补位数字”**：`solaris`、`federation`、`rribbon` 字体里 0–9 渲染为普通数字字形、`oldfont`/`ragunna`/`septimont` 无数字字形，这些都不属于《鸣潮百科》对照表的密码字符集；截图中若出现普通数字，按数字本身输出并注明“不在《鸣潮百科》对照表内/为字体补位字形”。
   - **空格**：工具按字体度量（字宽/左右边界）用几何法判定词间空格；若字距异常（透视、截断）可能误判，复核时以线图为准。孤立单字形行（`len(cells) ≤ 2`）上下文不足，一律视为需复核。

---

## 4. 标准工作流（含“切分防注意力涣散”）

> 原则：**不要盯着一整张复杂截图硬认**。先把图切成“整图 → 行 → 单字”小块，每次只看一小块，逐块确认后再拼回整句。

**Step 0 看原图与选路线**
用 `Read` 查看用户图片；能看清文字区域、背景是否纯色、文字大小。然后：

- **路线 A（干净截图：纯色/近纯色背景、字高 ≥ 18px、平直排版）** → 直接 `decode IMAGE --out DIR`。
- **路线 B（有背景干扰 / 文字只占一小块 / 文字太小 / 背景是渐变或照片）**：
  1. `slice IMAGE --mode grid --cols 2 --rows 2 --out DIR_SLICE`（宽图可 `--cols 3 --rows 2`），生成 `grid_overlay.png`（红竖线=原图 x 坐标，蓝横线=原图 y 坐标）和带 `origin=(x,y)` 的放大 `tile_*.png`。
  2. 逐张 `Read` tile，找到文字所在区域，记录其在**原图**中的大致 `x,y,w,h`。
  3. `decode IMAGE --roi x,y,w,h --out DIR`；背景不均匀/照片/光晕加 `--prep adaptive`；字小加 `--scale 2`（或 3）。
  4. 若一行内仍切不准（粘连/异物/符号），用 tile 坐标对每个字形写一个框：`decode IMAGE --boxes "x1,y1,w1,h1;x2,y2,w2,h2;..." --out DIR`（每个框=一个字形，按从左到右顺序）。
- **路线 C（只想先把文字切出来给人看）** → `slice IMAGE --mode auto --out DIR`，逐行 `Read lines/line_XX.png` 或总览 `_all_lines.png`。

**Step 1 自动解码与读报告**
运行 `decode`，读控制台输出（或 `DIR/report.json`）：记录每行的字体 id/中文名/`font_margin`/`text`/`status`，以及每格 `score/margin/status/candidates` 与 `notes`。

**Step 2 逐块视觉复核（关键，不可跳过）**
- `Read DIR/lines/line_XX.png`：每条线单独看（已放大、逐格有编号:字符与框线，下方标题给出整行转写）。
- 若有 `DIR/review/_needs_review.png` 或 `review/Lxx_cxx_*.png`：**必须**查看。拼图每格三栏 = `[实际截图字形 | 第一候选模板 | 第二候选模板]`，下方标注 `L行#格 -> 候选 分数 [状态]`、`2nd: 候选 分数 margin`。
- 需要确认字体系统时：`Read .trae/skills/wuwa-font-ocr/assets/reference/overview.png`（8 套字体速览）或对应 `ref_<id>.png`（上：应输出的现实文字；下：鸣潮字形）。
- 对 `CHECK/FAIL` 格：把 `actual` 与 `ref_<font>.png` 中候选字符的字形逐笔比对（特别是缺口位置、小点/尾钩、笔画数）。仍不能确定时，按 Step 3 放大/框选重跑。
- 肉眼认为工具切分错误（多字粘连、漏字、错行、误把图案当字）：优先 `--scale 2` + `--prep adaptive` + `--roi` 重跑；不行就 `slice --mode grid` 后用 `--boxes` 逐字框选重跑。

**Step 3 回读校验（对已有把握的文字做闭环）**
`verify IMAGE --font <id> --text "转写文字" --roi x,y,w,h`（无 ROI 可对全图，多行用换行/空格分隔均可），必须看到 `比对结果：一致 ✔` 才可把该文本作为“已校验”。
若不一致：看它给出的“识别文字”与差异位置，回到 Step 2 查图，以字形证据为准修正。

**Step 4 按固定格式输出**
最终回答必须包含：
1. **字体系统**：中文名 + 英文名（可附地区/来历一句话，来自《鸣潮百科》：如索拉里斯通用体最早见于今州；拉古那花体为黎那汐塔地区通用；七丘文字用于七丘；拉海洛文字用于拉海洛；联邦文字用于新/旧联邦；鸣潮数码管仅数字用于装饰与前瞻倒计时；鸣潮旧体为内测字体、当前版本无音区/讨伐强敌等场景仍用；黎那汐塔丝带体曾用于角色首曝海报）。
2. **转写结果**：按行给出。空格按工具结果；存疑字符写 `[A/B?]` 之类并单列“存疑清单”（含所在行/格、候选、原因）。已按同形候选结合上下文选定的一定要注明。
3. **可靠性说明**：汇总每行 OK/CHECK/FAIL 状态与人工复核结论；未通过的格子如实写“无法可靠辨认”，不要略过。
   **只要存在任何失败或存疑**（`FAIL`、`CHECK` 未能确认、`font_margin < 0.025`、无法辨认、同形歧义未决等），必须附上以下三个链接，推荐用户自行对照排查：
   - 文字对照表：https://wuwa.huijiwiki.com/p/830
   - 文字转换器：https://wuwa.huijiwiki.com/p/13817 （打不开可用备用镜像：https://wuwapedia.github.io/WuWaFontConverter/ ）
   - 字体考据分类（含图片示例）：https://wuwa.huijiwiki.com/p/1382
   若用户想自行对照或使用离线工具，可同时告知本地已有资源（见第 0.2 节）：`assets/offline/对照表/`（对照表图片）、`assets/offline/鸣潮文字转换器_离线版.html`（单文件离线转换器）、`assets/offline/鸣潮字体包.zip`（字体安装包）。
4. **来源**：**默认不要每次回答都输出来源声明**（来源已记在 skill 内：`assets/fonts.json`、`references/mapping.md`）。仅当用户询问来源/依据、或要求自行确认时，清楚回答：对照表与转换规则来自《鸣潮百科》灰机wiki（https://wuwa.huijiwiki.com/）「文字对照表」https://wuwa.huijiwiki.com/p/830 、「文字转换器」https://wuwa.huijiwiki.com/p/13817 。用到 索拉里斯通用体的句点/句号写作 A、拉海洛文字的数学 x、拉古那花体的双 H、七丘文字无 J/Z 等规则时，如用户问依据再注明“据《鸣潮百科》文字对照表”。

---

## 5. 失败与拒答话术（不得硬猜）

> **凡进入本节任一情况，回答中都必须附上 Step 4 第 3 条的三个链接（文字对照表、文字转换器、字体考据分类），推荐用户自行对照排查；并可告知本地已备有离线对照表图片与离线转换器（见第 0.2 节路径）。**

- **完全无法匹配/非标准字形**：“截图中该处文字不符合 8 套字体的标准印刷字形（可能是手写体/强烈透视/弯曲/模糊/只是图案），无法可靠转写。请提供更正面的裁剪（只保留该行文字、背景尽量纯净、字高不低于约 18px），或把原图按文字区域截一块发我。”
- **伪文字**：“该字形属于《鸣潮百科》标注为‘暂无对照关系’的 {瑝珑/稷廷/隧者/几何方块/苇原} 文字，目前没有可用的现实文字对照，无法翻译。”
- **同形歧义无法区分**：“此处字形在 A 与 B 之间无法从像素区分（同形/低分辨率）；结合上下文推测为 X，但请以原图更清晰的版本为准。”
- **字体判定存疑**（`font_margin < 0.025`）：“该行字形同时接近 {字体1} 与 {字体2}，无法确定字体系统；请提供更清晰的截图或该区域的放大图。”

（以上每种情况都在末尾附上三个链接，并加一句：可到这三个页面自行对照排查：文字对照表 https://wuwa.huijiwiki.com/p/830 、文字转换器 https://wuwa.huijiwiki.com/p/13817（备用镜像 https://wuwapedia.github.io/WuWaFontConverter/ ）、字体考据分类 https://wuwa.huijiwiki.com/p/1382 。）

---

## 6. 目录结构

```
.trae/skills/wuwa-font-ocr/
├── SKILL.md                     # 本文件
├── README.md                    # 仓库说明（安装、用法、来源与声明）
├── LICENSE                      # MIT 协议（Copyright (c) 2026 鸣潮百科协作组）
├── scripts/
│   ├── wuwa_font.py             # 主程序：info/reference/slice/decode/verify/encode（双向）
│   ├── export_compare_tables.py # 导出对照表图片（现实文字与鸣潮字形对照 PNG）
│   └── install_offline_assets.py# 安装/初始化离线资源（离线 HTML、字体、字体包、对照表、清单）
├── assets/
│   ├── fonts.json               # 8 套字体元数据、字符集、特殊规则、来源
│   ├── fonts/*.ttf              # 8 个字体文件
│   ├── _cache/                  # 字形模板缓存（首次自动生成）
│   ├── reference/               # 识别用对照图（overview.png + ref_<id>.png）
│   └── offline/                 # 本地离线资源（安装脚本生成/维护）
│       ├── 鸣潮文字转换器_离线版.html   # WuWaFontConverter 离线单文件转换器（字体内嵌）
│       ├── 鸣潮字体包.zip              # 8 ttf + 一键安装.bat + 一键卸载.bat + 说明.txt
│       ├── 对照表/                     # 全部白底/透明、分字体白底 PNG、全字体预览
│       └── manifest.json               # 资源清单（路径、大小、sha256、来源）
└── references/mapping.md        # 各字体字符集与特殊规则速查（文字版）
```
