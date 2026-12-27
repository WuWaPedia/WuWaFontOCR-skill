# 鸣潮文字OCR · AI Skill（v2.0.1 · Route 2.5）

为 AI Agent 打造的《鸣潮》文字识别与双向转换 Skill，由 **《[鸣潮百科](https://wuwa.huijiwiki.com/)》[协作组](https://github.com/WuWaPedia)** 出品。

- **[鸣潮百科](https://wuwa.huijiwiki.com/)**：[文字对照表](https://wuwa.huijiwiki.com/p/830) · [文字转换器](https://wuwa.huijiwiki.com/p/13817) · [文字识别台](https://wuwa.huijiwiki.com/p/39079) · [字体考据](https://wuwa.huijiwiki.com/p/1382)
- **GitHub Pages**：[WuWaFontOCR](https://wuwapedia.github.io/WuWaFontOCR/)（仓库：[WuWaPedia/WuWaFontOCR](https://github.com/WuWaPedia/WuWaFontOCR)，无需 AI / 浏览器本地离线推理）
- **文字转换器**：[WuWaFontConverter](https://wuwapedia.github.io/WuWaFontConverter/)（仓库：[WuWaPedia/WuWaFontConverter](https://github.com/WuWaPedia/WuWaFontConverter)）

---

## v2.0（Route 2.5）核心升级

相比 v1（纯模板匹配），v2.0 升级为 **「RapidOCR 检框 + 轻量 ONNX 字体路由 + 7 语系专精 CTC 识别器 + 校准字符格网」** 流水线，并保留完整的正向生成与离线资源体系：

- **9 类字体路由器 + 7 套专精 INT8 ONNX 模型（全套仅 `11.32 MB`）**：自动区分 7 套鸣潮文字、普通中英文 UI 与暂无对照伪文字（`wuwa_prob` + 温度校准），并支持 `--font <id>` 强制锁定语系。
- **逐字校准置信度与 Top-3 候选格网（Character Lattice）**：在 130 张真实游戏截图与 2D PV 基准评测中达到 **79.0% 行召回、59.1% 整行精确匹配、4.2% 命中行 CER、0.0083 字符校准 ECE、99.3% Top-3 召回、100% 负样本拒识**。
- **Agent 上下文 Token 成本降低 80.6%**：`SKILL.md` 从 `27.6 KB` 精简至 `~4.4 KB`，多数高置信结果仅需核对一张拼图即可定稿，不再反复切网格盲猜。
- **本地推理提速 2.43×**：针对 Windows/桌面 CPU 优化 RapidOCR 线程与懒加载，常规截图热启动单图耗时约 `0.7–2.6s`。
- **竖排灯牌自动识别与多行段落拆行**：自动聚合竖排碎框并三向评分（正立竖排字列 / ±90° 旋转竖字），提供 `--split-paragraphs auto|on|off` 自动拆分多行密集段落，并对 `<14px` 极小字启用双三次插值 + 限幅锐化矫正。
- **完整保留 v1 正向生成与降级兼容**：支持 `wuwa_font.py encode`（PNG/SVG）、`verify`、离线转换器 HTML、字体包与对照表；若环境暂未安装 ONNX 依赖，可无缝回退至模板匹配。

---

## 支持的 7 套字体

| id | 文字系统 | 英文名 | 对照字符集（《[鸣潮百科](https://wuwa.huijiwiki.com/)》[对照表](https://wuwa.huijiwiki.com/p/830)） | 备注 |
| --- | --- | --- | --- | --- |
| `solaris` | 索拉里斯通用体 | WuWa Solaris Universal | `A–Z`、`, . : ; / ( ) [ ]`（35） | 最常见；`.` 为双小点；部分文本句号写作 `A` 字形 |
| `ragunna` | 拉古那花体 | WuWa Ragunna Decorated | `A–Z`（27） | `H` 有大写 `H` 与花体小写 `h` 两种写法 |
| `septimont` | 七丘文字 | WuWa Septimont Digital | `A–Z` 除去 `J`、`Z`（24） | 字距极紧镂空方块风；无 J/Z |
| `lahai-roi` | 拉海洛文字 | WuWa Lahai-Roi Regular | `0–9`、`A–Z`、`% .`、`Δ Θ Μ Π Σ Φ Ψ`、`∂`、`𝑋`（47） | 拉丁 `X` 与数学变量 `𝑋` 区分 |
| `federation` | 联邦文字 | WuWa Federation | `A–Z`、`.`（27） | `W` 为左右分离部件；`X` 圆环、`O` 带小尾钩 |
| `digitaltube` | 鸣潮数码管 | WuWa Digital Tube | `0–9`（10） | 分段式数字；注意 `6/8`、`5/6`、`3/5` 缺口 |
| `oldfont` | 鸣潮旧体 | WW Old Font | `A–Z` 及 `" ' , - . :` | 内测旧体，无数字 |

---

## 目录结构

```text
WuWaFontOCR-skill/
├── SKILL.md                         # 精简版 Skill 指令（Route 2.5 工作流与安全红线）
├── README.md                        # 本文件
├── requirements.txt                 # Python 依赖清单
├── LICENSE                          # MIT 协议（Copyright (c) 2026 鸣潮百科协作组）
├── models/                          # Route 2.5 INT8 ONNX 模型包（共 11.32 MB）
│   ├── models_manifest.json         # 模型清单、词表与温度校准参数
│   ├── font_cls.onnx                # 9 类字体路由器（0.94 MB）
│   └── rec_<font>.onnx              # 7 套语系专精 CTC 识别器（各 ~1.48 MB）
├── scripts/
│   ├── route2_ocr.py                # 主识别入口（Route 2.5 神经 OCR + 字符格网）
│   ├── route1_ocr.py                # RapidOCR 检测、透视矫正、UI 过滤与 Route 1 回退
│   ├── lattice_schema.py            # Character Lattice JSON 结构定义与汇总
│   ├── vocab.py                     # 7 套确定性词表与校准 CTC 解码（零 PyTorch 依赖）
│   ├── wuwa_font.py                 # 正向生成 encode / 校验 verify / 切片 slice / 零模型回退
│   ├── export_compare_tables.py     # 导出对照表 PNG
│   └── install_offline_assets.py    # 初始化/更新离线转换器 HTML、字体包与对照表
├── assets/
│   ├── fonts.json                   # 7 套字体规范元数据
│   ├── fonts/*.ttf                  # 7 个官方对照字体文件
│   ├── _cache/                      # 字形模板缓存（按需重建）
│   ├── reference/                   # 识别速查对照图（overview.png + ref_<id>.png）
│   └── offline/                     # 离线转换器 HTML、鸣潮字体包.zip、对照表 PNG
├── references/mapping.md            # 字符集规则、拒答模板与参考链接
└── example/                         # 示例截图
```

---

## 快速开始

### 1. 安装依赖（Python 3.9+）

```powershell
pip install -r requirements.txt
```

> 若仅需正向生成或零模型模板匹配，仅安装 `pip install pillow numpy scipy fonttools` 即可使用 `scripts/wuwa_font.py`。

### 2. 安装到 Agent

直接向你的桌面端 AI 工具发送本仓库地址 `https://github.com/WuWaPedia/WuWaFontOCR-skill`（或从 Releases 下载压缩包本地安装），并按提示执行一次离线资源初始化：

```powershell
python "<skill目录>/scripts/install_offline_assets.py"
```

### 3. 命令行直接体验

```powershell
# 自动识别（默认路由 + 多行软投票 + 微缩字/斜体救援）
python scripts/route2_ocr.py decode example/uili-1.jpg --out out_demo --font auto

# 已知语系时强制锁定（如联邦文字 / 拉海洛文字）
python scripts/route2_ocr.py decode example/uili-1.jpg --out out_demo --font federation

# 正向生成鸣潮字形（PNG + SVG）
python scripts/wuwa_font.py encode "FEDERATION" --font federation --format both --out out_demo/fed
```

---

## 示例

![示例1](example/uili-1.jpg)
![示例2](example/uili-2.jpg)
![示例3](example/uili-3.jpg)
<hr>
<p align="center">
  <strong>欢迎关注<a href="https://wuwa.huijiwiki.com/wiki/首页">《鸣潮百科》灰机wiki</a></strong><br>
  <a href="https://wuwa.huijiwiki.com/wiki/首页">
    <img src="https://raw.githubusercontent.com/WuWaPedia/.github/refs/heads/main/profile/MCBK-Shurikenmaru.png" alt="鸣潮百科">
  </a>
</p>
<p align="center"><strong>玩家共建的百科全书 · 索拉里斯的<a href="https://wuwa.huijiwiki.com/wiki/分类:杂谈" title="分类:杂谈">杂学</a>中心</strong></p>
