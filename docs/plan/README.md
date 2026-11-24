# PaG-Grasp 中文技术方案

这份工程将 PaG-Grasp 的模型设计整理为**中文详细文档**，用于七天内在单张 RTX 3090（24GB）上开发语言驱动二维抓取检测模型。正文不是已完成的实验论文，而是可落地的技术计划。

## 阅读顺序

1. `PaG_Grasp_中文技术方案.pdf` — **首先阅读**；7 页 CVPR 风格双栏方案。包含完整网络张量流、数学公式、训练损失、实验设计及风险回退。
2. `PaG_Grasp_中文技术方案.md` — 相同核心内容的中文 Markdown，方便逐段修改和交给代码 Agent。
3. `figures/pag_grasp_pipeline_zh.png` / `.pdf` / `.svg` — 中文 Pipeline；PDF/SVG 为矢量版。
4. `PaG_Grasp_中文技术方案.tex` + `refs.bib` + `cvpr.sty` — 可编辑 LaTeX 源码。
5. `prototype/heads.py` — 上一阶段的最小预测头原型，**只做过模拟张量前向与反传检查**，不是完整数据读取、训练及评价工程。

## 网络一览

- 冻结的 `Florence-2-large-ft`：生成指令相关候选框 $B_T$ 和可提取的多模态条件向量 $z_T$（需验证安装版本的接口）。
- 冻结的 `DINOv2-S/14`：在 448×448 工作画布上产生 32×32×384 的 Patch 特征。
- 可训练 `Dense Adapter`：输出 128×128×128 的稠密特征。
- `Part-Grounding Head`：用 $z_T$ 和软空间先验 $R_T$ 预测语言相关的部件响应 $A_T$。
- `Geometry Head`：仅用视觉特征预测可抓取性 $Q_g$、$\sin(2\theta)$、$\cos(2\theta)$、$w$ 与 $h$。
- 融合：$S_T(u)=Q_g(u)A_T(u)$，由最高分位置解码五参数抓取矩形。
- 特定创新约束：对**加入 Florence Box Prior 之前**的原始空间定位 Logit $\tilde a_T$ 构造同图异指令 Prompt-Swap Ranking Loss。

## 如何编译中文 PDF

在工程根目录执行：

```bash
xelatex -interaction=nonstopmode PaG_Grasp_中文技术方案.tex
xelatex -interaction=nonstopmode PaG_Grasp_中文技术方案.tex
```

项目已经附带 `.bbl` 供不具备 BibTeX 的本地预览使用。要重新生成参考文献可在拥有 BibTeX 的 LaTeX 环境中运行正常编译流程。编译需要系统预装支持中文的字体（如 Noto Serif/Sans CJK），**工程不附带任何字体文件**。

## 重要说明

- `cvpr.sty` 是原工程的**离线 CVPR 相容预览样式**，不是官方 Author Kit 文件；正式两页英文投稿需替换为官方 `cvpr.sty` 并重新校验页数。
- 文档中所有数字性质的超参数、训练时长和数据规模都是实施建议；未在用户实验室 RTX 3090 上实际跑过。
- 部件 Mask 的对齐关系、Florence Encoder 的具体特征抽取方式、抓取标注坐标与角度约定，都需要从真实数据和运行环境核对。
- 中文详细版没有两页上限；测试最终要求的英文 PDF **仍必须不超过两页（含参考文献）**。
