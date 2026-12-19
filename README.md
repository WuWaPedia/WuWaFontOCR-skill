# 鸣潮文字OCR-AI_skill

识别《鸣潮》截图中的文字系统，在**鸣潮字形 ⇄ 现实文字**之间双向转换的AI Skill。

- **识别（逆向：鸣潮字形 → 现实文字）**：`decode` / `slice` / `verify`。不是“看图猜字”：基于同源字体文件的字形模板匹配 + 逐字体整行动态规划切分，给出逐字候选、分数、分差与`OK / CHECK / FAIL`状态，并要求AI逐行/逐格视觉复核。
- **生成（正向：现实文字 → 鸣潮字形）**：`encode`直接把现实文字按指定字体渲染为PNG与纯矢量SVG；也可用自带的离线版转换器HTML交互式生成与导出。若用户说的“逆向/反向转换”指把现实文字转回鸣潮文字，同样支持。
- 自带**切分防注意力涣散**产物：行切片、单格对照拼图（实际字形vs候选模板）、坐标网格与分块放大图。
- 自带**一整套本地离线资源**：单文件离线版转换器HTML（现实文字 → 鸣潮字形，支持PNG/SVG/全部字符对照表导出）、对照表图片、鸣潮字体包（含一键安装/卸载脚本）。
- 对照表与转换规则来自[《鸣潮百科》灰机wiki](https://wuwa.huijiwiki.com/)，本skill（[WuWaFontOCR-skill](https://github.com/WuWaPedia/WuWaFontOCR-skill)）是转换器（[WuWaPedia/WuWaFontConverter](https://github.com/WuWaPedia/WuWaFontConverter/)）的姊妹项目。

---

## 支持的字体

| id            | 文字系统       | 英文名                 | 对照字符集（《鸣潮百科》对照表）                 | 备注                                                         |
| ------------- | -------------- | ---------------------- | ------------------------------------------------ | ------------------------------------------------------------ |
| `solaris`     | 索拉里斯通用体 | WuWa Solaris Universal | A–Z、`, . : ; / ( ) [ ]`（35）                   | 最常见；`.`的字形是两个并排小点；《鸣潮百科》注明部分文本句号写作`A`的字形 |
| `ragunna`     | 拉古那花体     | WuWa Ragunna Decorated | A–Z（27）                                        | `H`有两种写法（大写H与小写h字形不同，都对应H）               |
| `septimont`   | 七丘文字       | WuWa Septimont Digital | A–Z去掉J、Z（24）                                | 字距极紧、镂空方块风；字体文件里J/Z是拉古那花体的占位字形    |
| `lahai-roi`   | 拉海洛文字     | WuWa Lahai-Roi Regular | 0–9、A–Z、`% .`、`Δ Θ Μ Π Σ Φ Ψ`、`∂`、`𝑋`（47） | `X`（拉丁X）与`𝑋`（数学变量x）是两种字形                     |
| `federation`  | 联邦文字       | WuWa Federation        | A–Z、`.`（27）                                   | `W`由两块分离部件组成；`X`像圆环、`O`带尾钩                  |
| `digitaltube` | 鸣潮数码管     | WuWa Digital Tube      | 0–9（10）                                        | 分段式数字；`6/8`、`5/6`、`3/5`需看逐段差异                  |
| `oldfont`     | 鸣潮旧体       | WW Old Font            | A–Z及标点`" ' , - . :`                           | 内测旧字体；无数字                                           |

---

## 目录结构

```
wuwa-font-ocr/                       ← 仓库根目录 = skill 目录
├── SKILL.md                         # Skill 主说明（AI 执行规则与工作流）
├── README.md                        # 本文件
├── LICENSE                          # MIT协议（Copyright (c) 2026 鸣潮百科协作组）
├── example/                         # 示例截图（README展示用）
├── scripts/
│   ├── wuwa_font.py                 # 主程序（双向）：info / reference / slice / decode / verify / encode
│   ├── export_compare_tables.py     # 导出对照表图片（现实文字与鸣潮字形对照 PNG）
│   └── install_offline_assets.py    # 安装/初始化离线资源（离线 HTML、字体、字体包、对照表、清单）
├── assets/
│   ├── fonts.json                   # 7 套字体元数据、字符集、特殊规则、来源
│   ├── fonts/*.ttf                  # 7 个字体文件（字形模板来源）
│   ├── _cache/                      # 字形模板缓存（可删除重建）
│   ├── reference/                   # 识别用对照图：overview.png + ref_<id>.png
│   └── offline/                     # 本地离线资源（安装脚本生成/维护）
│       ├── 鸣潮文字转换器_离线版.html      # WuWaFontConverter 离线单文件转换器（字体内嵌）
│       ├── 鸣潮字体包.zip                 # 7 ttf + 一键安装.bat + 一键卸载.bat + 说明.txt
│       ├── 对照表/                        # 全部白底/透明、7 张分字体白底 PNG、全字体预览
│       └── manifest.json                  # 资源清单（路径、大小、sha256、来源）
└── references/mapping.md            # 各字体字符集与特殊规则速查（文字版）
```

---

## 快速开始

### 1. 环境依赖

- Python 3.9+
- `pillow`、`numpy`、`scipy`、`fonttools`

```powershell
pip install pillow numpy scipy fonttools
```

### 2. 安装到Agent

把从[Releases](https://github.com/WuWaPedia/WuWaFontOCR-skill/releases)下载的压缩包`wuwa-font-ocr-skill.zip`保存在本地，把本地路径发给你的桌面端AI工具，让其安装/学习这个Skill（或直接发送仓库链接：[WuWaPedia/WuWaFontOCR-skill](https://github.com/WuWaPedia/WuWaFontOCR-skill)）。

### 3. 首次安装会初始化离线资源

```powershell
python "<skill目录>/scripts/install_offline_assets.py"
```

脚本会完整做一遍：

1. 从GitHub Pages部署页保存**离线版HTML**（联网失败自动保留包内自带副本）；
2. 校验/更新7个字体文件（GitHub raw → Gitee镜像raw → 包内副本），有变化时重建模板缓存；
3. 重建`鸣潮字体包.zip`（与转换器页面「安装字体包」按钮产物一致）；
4. 导出**对照表图片**到`assets/offline/对照表/`；
5. 写入资源清单`assets/offline/manifest.json`。

可选参数：`--offline`完全不联网（只用包内自带副本）；`--refresh`强制重新下载离线HTML与字体。

---

## 示例
![示例1](example/uili-1.jpg)
![示例2](example/uili-2.jpg)
![示例3](example/uili-3.jpg)
![示例4](example/uili-4.jpg)
![示例5](example/uili-5.jpg)

成功识别出使用拉海洛文字写的`Trial Production`（试作型）。

---

## 本地离线资源

| 需求                                    | 本地路径（相对skill目录）                                 | 用法                                                         |
| --------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------ |
| 想自己输入文字生成鸣潮字形 / 离线转换器 | `assets/offline/鸣潮文字转换器_离线版.html`               | 单文件、字体以base64内嵌HTML、**无需联网**；用任意浏览器打开即可。支持现实文字 ↔ 鸣潮字形互转、切换7套字体、软键盘、字号/字距/行距/字色/底色/对齐、导出PNG/SVG、导出全部字符对照表；页面导出条自带「安装字体包」按钮 |
| 想安装字体到电脑                        | `assets/offline/鸣潮字体包.zip`（或`assets/fonts/*.ttf`） | 解压后双击`一键安装.bat`安装到当前Windows用户，安装后**重开Office/PS等软件**；`一键卸载.bat`卸载；字体列表见包内`说明.txt`。安装后的字体名：WuWa Solaris Universal / WuWa Ragunna Decorated / WuWa Septimont Digital / WuWa Lahai-Roi Regular / WuWa Federation / WuWa Digital Tube / WW Old Font |
| 想看/发对照表                           | `assets/offline/对照表/`                                  | `对照表_全部_白底.png`、`对照表_全部_透明.png`、7张`对照表_<id>_<中文名>_白底.png`、`全字体预览.png`；卡片上方为鸣潮字形、下方为对应现实文字 |
| 查资源是否齐全                          | `assets/offline/manifest.json`                            | 记录路径、大小、sha256、来源与生成时间                       |

资源缺失时重新运行`scripts/install_offline_assets.py`即可补齐。

---

## 命令行用法

以下`<script>`指`scripts/wuwa_font.py`。

```powershell
python "<script>" info
# 列出 7 套字体、字符集、注意事项、暂无对照的伪文字、本地离线资源路径

python "<script>" reference
# 重新生成识别用对照图：assets/reference/overview.png 与 ref_<id>.png

python "<script>" slice "截图.png" --mode auto
# 按行切分输出放大线图 lines/line_XX.png

python "<script>" slice "截图.png" --mode grid --cols 2 --rows 2
# 输出带原图坐标的 grid_overlay.png 与带 origin 的分块放大切片 tile_*.png

python "<script>" decode "截图.png" --out "out_dir"
# 自动识别字体并转写；输出 report.json / overlay.png / lines/ / review/

python "<script>" decode "截图.png" --roi 120,80,600,60 --prep adaptive --scale 2
# 只识别指定区域；--prep adaptive 适合渐变/照片/光晕背景；--scale 2 适合字高 < 18px 的小字

python "<script>" decode "截图.png" --boxes "x1,y1,w1,h1;x2,y2,w2,h2;..."
# 手动逐字给框（原图像素坐标，每框一个字形），用于粘连/切分困难的场景

python "<script>" verify "截图.png" --font solaris --text "CLASS TETHYSSYSTEM" --roi 0,38,500,40
# 回读校验：用指定字体识别并与声称文字逐字比对，输出 一致 ✔ / 不一致 ✘

python "<script>" encode "MAY YOUR SOUL WANDER NO MORE" --font solaris --format both --out "out/waves"
# 生成方向（现实文字 → 鸣潮字形）：输出 out/waves.png 与 out/waves.svg（纯矢量路径，无需字体）；
# 支持 --size / --fg / --bg（transparent 透明底）/ --pad / --spacing / --line-height / --allow-missing

python "<script>" encode "SEPTIMONT GLORY" --font septimont --bg transparent --fg "#ffffff" --format png
# 生成后可用 decode 回读校验：python "<script>" decode "out/waves.png" --out "out/check"
```

### encode（现实文字 → 鸣潮字形）要点

- `--font`必须指定（默认`solaris`）：`solaris / ragunna / septimont / lahai-roi / federation / digitaltube / oldfont`。
- 自动按字体规范归一化输入并提示：小写英文字母转大写；`ragunna`输入小写`h`使用H的第二种花体写法；`lahai-roi`数学变量x请直接输入`𝑋`（与拉丁`X`是两种字形）。
- 字体不含的字符（如`ragunna`/`septimont`无数字、`digitaltube`仅数字、`septimont`无J/Z）会报错并列出（退出码2）；可换字体/删改字符，或加`--allow-missing`以红色虚线框占位。
- 生成的PNG再交给`decode`回读，应得到同一字体与相同文本（7套字体实测回读全部`OK`）。
- 需要交互式混排、调字距/行距/颜色/对齐、导出全部字符对照表时，直接使用离线版转换器`assets/offline/鸣潮文字转换器_离线版.html`。

### decode输出说明

- `report.json`：每行的字体id / 中文名 / 各字体得分 / `font_margin`（字体判定差距）/ `text` / `status`，以及每格`bbox`、`char`、`score`、`margin`、`status`、`candidates`、`notes`。
- `overlay.png`：原图上逐格框选与标注（绿OK / 橙CHECK / 红FAIL）。
- `lines/line_XX.png`、`lines/_all_lines.png`：逐行放大线图（已切分，逐格标注“序号:字符”）。
- `review/Lxx_cxx_<状态>.png`、`review/_needs_review.png`：待复核格拼图，每格三栏 =「实际字形 | 第一候选模板 | 第二候选模板」+ 分数/分差。

### 判定阈值

| 状态    | 条件                                                  | 处置                                                         |
| ------- | ----------------------------------------------------- | ------------------------------------------------------------ |
| `OK`    | 同字体匹配分 ≥ 0.84且与同字体次优不同字符分差 ≥ 0.035 | 行内全部OK且`font_margin ≥ 0.03`可下确定结论（仍建议抽看线图） |
| `CHECK` | 分数0.72–0.84，或分差 < 0.035                         | 必须查复核图与`assets/reference/ref_<font>.png`人工确认；无法确认标为存疑 |
| `FAIL`  | 匹配分 < 0.72                                         | 不得当作已识别；尝试放大/裁ROI/手动框选；仍失败则如实说无法可靠辨认 |

---

## 特殊规则

- **索拉里斯通用体**：`.` = 两个并排小点（单点才是`,`）；连续句点与连续逗号在字形上同形，工具会把相邻成对小点合并为`.`并在`notes`说明；《鸣潮百科》注明部分文本句号写作`A`的字形。
- **拉古那花体**：`H`与`h`变体都对应`H`。
- **拉海洛文字**：拉丁`X`与数学变量`𝑋`（《鸣潮百科》对照表最后一格）字形不同，工具输出`𝑋`；小写希腊字母与大写同形，统一输出大写。
- **七丘文字**：没有J/Z写法；出现拉古那花体的J/Z字形时应判为拉古那花体。
- **补位数字**：`solaris`、`federation`字体中的0–9为普通数字字形，不属于《鸣潮百科》对照表密码字符集；`ragunna`、`septimont`、`oldfont`无数字字形。

---

## 准确性、失败处理与限制

- 合成回归（字体 × 干净/深底彩字/白字深底/小字+JPEG/模糊/大字号/18px 7种条件，共217例）：212例完全正确；剩余5例均为数码管在极端模糊或18px下的失真，**全部被标为`FAIL`**，没有“错却判OK”的静默错误。
- 真实《鸣潮百科》示例图：黑海岸PV代码图可正确解出`CLASS TETHYSSYSTEM`等清晰行（模糊/缺字处如实`FAIL`）；旧体示例ROI解出`WUTHERINGWAVES`（低分格如实`CHECK/FAIL`）；手写联邦体与透视日记页明确`FAIL`，不编造。
- 输出限制：手写体/连笔花体、强烈透视或弯曲弧形排版、旋转文字、极低分辨率（字高 < 约16px）、严重模糊遮挡、非标准变体。遇到时工具低分，skill规定不硬猜。当识别失败/存疑时，会向用户提供[《鸣潮百科》灰机wiki](https://wuwa.huijiwiki.com/)的三个链接（[文字对照表](https://wuwa.huijiwiki.com/p/830)、[文字转换器](https://wuwa.huijiwiki.com/p/13817)、[字体考据](https://wuwa.huijiwiki.com/p/1382)）以及本地对照表图片/离线转换器路径，建议自行核查。

---

## 来源与使用声明

- **文字对照表与转换规则**：[《鸣潮百科》灰机wiki](https://wuwa.huijiwiki.com/)
- **本skill仓库**：https://github.com/WuWaPedia/WuWaFontOCR-skill（[Gitee镜像](https://gitee.com/fisher4124/WuWaFontOCR-skill/)）
- **离线版转换器、字体文件、字体包**来自姊妹项目：[WuWaPedia/WuWaFontConverter](https://github.com/WuWaPedia/WuWaFontConverter)
  - GitHub：https://github.com/WuWaPedia/WuWaFontConverter
  - Gitee镜像：https://gitee.com/fisher4124/WuWaFontConverter
  - 在线版：https://wuwapedia.github.io/WuWaFontConverter/
- *本工具由《[鸣潮百科](https://wuwa.huijiwiki.com/)》[协作组](https://github.com/WuWaPedia/)制作，基于[MIT协议](LICENSE)发布，与库洛游戏无关。*

<hr>
<p align="center">
  <strong>欢迎关注<a href="https://wuwa.huijiwiki.com/wiki/首页">《鸣潮百科》灰机wiki</a></strong><br>
  <a href="https://wuwa.huijiwiki.com/wiki/首页">
    <img src="https://raw.githubusercontent.com/WuWaPedia/WuWaFontConverter/main/build/Wuwapedia.png" alt="鸣潮百科">
  </a>
</p>
<p align="center"><strong>玩家共建的百科全书 · 索拉里斯的<a href="https://wuwa.huijiwiki.com/wiki/分类:杂谈" title="分类:杂谈">杂学</a>中心</strong></p>
