# PaG-Grasp：部件感知定位与几何解耦的语言驱动抓取检测

> 中文详细技术方案 | 单张 RTX 3090（24GB）| 7 天 | 预实验阶段，未宣称实际实验结果。

# 摘要

本方案研究给定一张 RGB 图像与自然语言抓取指令，预测一个二维旋转抓取矩形 $(x,y,w,h,\theta)$ 的任务。考虑七天开发周期和单张 RTX 3090（24GB）的算力约束，提出 PaG-Grasp：冻结 Florence-2-large-ft 以获得语言条件区域先验及多模态特征，冻结 DINOv2-S/14 以获取稠密视觉特征，仅训练轻量的部件定位分支、几何抓取分支和融合模块。语言分支决定“抓哪里”，视觉几何分支预测“怎么抓”，两者通过位置相关的乘性门控联合选取抓取矩形。进一步在同一图像的不同有效抓取指令之间，引入对*空间先验注入前的可学习定位 Logit* 施加的 Prompt-Swap Ranking Loss，以缓解模型忽略语言的问题。本文详细给出模型张量流、公式、标签构造、训练伪代码、实验方案、失败降级策略和七天实施检查点。**本文件仅为研究设计，不包含已经取得的精度结果；最终测试仍需使用官方 CVPR 模板提交两页英文论文。**

# 模型 Pipeline 与结构图

![PaG-Grasp 网络结构及训练监督](figures/pag_grasp_pipeline_zh.png)

# 任务定义、开发目标与研究定位

## 题目要求与边界

测试要求是 Language-driven Grasp Detection：给定图像 $I$ 与指令 $T$，输出五参数旋转矩形 $G=(x,y,w,h,\theta)$，其中 $(x,y)$ 表示矩形中心，$w,h$ 表示矩形宽高，$\theta$ 是图像平面内旋转角。Grasp-Anything++  提供语言相关抓取监督及部件级 Mask 数据。任务评分强调 Idea、Coding 和 Writing 的完整度，不要求在七天内击败当前最优方法。

本文目标不是训练机器人六自由度抓取，也不进行真实机械臂动力学验证；只解决*指令条件下的二维平面抓取检测*。要求形成清晰的可复现流程：数据验证、最小基线、改进模块、消融、定性分析与两页英文短论文。

## 为什么不是直接微调大 VLM

Florence-2  能够根据文本进行短语定位，但输出通常是对象框或区域描述，并非符合夹爪几何定义的五参数抓取矩形。若直接让生成式 VLM 自回归预测 $(x,y,w,h,\theta)$，连续角度与精细坐标不容易学习，且全模型训练及多组消融对 24GB 显存和七天周期不友好。

因此采用**“预训练 VLM 负责语义、稠密 ViT 负责局部几何、小型任务头负责可学习的抓取决策”**的设计。注意 DINOv2  虽然由 ViT 构成，但它不接收语言指令；Florence-2 才是本方案中的 VLM。

## 核心假设与可检验贡献

- **假设 H1：**同一物体/场景下，语言指令主要影响目标与部件定位，而局部夹爪角度和宽度主要依赖视觉几何，因此显式分支解耦有助于提高数据效率。

- **假设 H2：**只给出图文抓取 GT 的普通监督，模型仍可能学习“图中最容易抓的位置”，忽略文本；同图异指令的成对排序约束能提高真实的语言敏感性。

- **假设 H3：**Florence 框虽不精确，但可作为*软先验*而非硬裁剪，辅助目标部件学习，避免候选框偏差完全锁死后续预测。

这三项均为**待实验证实的研究假设**。Mask、FiLM、目标定位、解耦学习不是从未出现过的原创概念，已有 MaskGrasp、MapleGrasp 等相关工作 ；本方案的可主张贡献是特定的轻量架构、*先验前*成对指令排序目标，以及在同等训练预算下的消融证据。

# 整体网络：输入、输出与张量流

## 符号与样本组织

记一张图片为 $I\in\mathbb{R}^{3\times H_0\times W_0}$，一条语言指令为 $T$，其全部正确抓取标注构成集合 $$\mathcal G_T=\left\{G_k=(x_k,y_k,w_k,h_k,\theta_k)\right\}_{k=1}^{K_T}.$$ 对应部件或目标掩码记为 $M_T\in\{0,1\}^{H_0\times W_0}$。同一图片可能有 $T_1,T_2,\ldots$，每条指令都应当与自己的物体/部件 ID、Mask 和抓取矩形集合正确对应。推理阶段的输入只有 $(I,T)$，预测 $$\hat G(I,T)=(\hat x,\hat y,\hat w,\hat h,\hat\theta).$$ 若一个样本包含多个有效 GT，训练目标不能仅随意取第一个：应对全部有效中心构造目标热力图，或对多个有效角度/尺寸采用合理的多解处理。

## 空间对齐约定

建议建立统一 $448\times448$ 的**工作画布** $\bar I$。对于 Grasp-Anything 原始正方形图像，统一缩放容易处理；对于非正方形图像，则推荐*等比例缩放 + Padding*，记录从原始图像到工作画布的仿射变换 $\mathcal T$，避免非等比缩放引起旋转角与矩形尺寸的几何变化。

Florence 和 DINO 仍应使用*各自官方 Processor 的归一化与图像处理*。二者返回的预测框、Patch 特征和标注须统一映射到工作画布坐标。若官方模型内部进行了额外的 Resize/Crop，需要利用其返回或明确记录的几何变换恢复坐标，不能默认各自输入的像素位置完全一致。

<div id="tab:shapes">

| 模块 / 数据             | 张量形状或内容    |
|:------------------------|:------------------|
| 统一画布 $\bar I$       | $[B,3,448,448]$   |
| DINOv2-S Patch          | $[B,384,32,32]$   |
| Florence 候选框 $B_T$   | $[B,4]$，xyxy     |
| Florence 条件向量 $z_T$ | $[B,d_F]$         |
| Dense Adapter 输出 $F$  | $[B,128,128,128]$ |
| 部件概率图 $A_T$        | $[B,1,128,128]$   |
| 几何抓取图 $Q_g$        | $[B,1,128,128]$   |
| 方向 / 尺寸             | $[B,4,128,128]$   |
| 最终抓取矩形 $\hat G$   | $[B,5]$           |

默认数据流与张量形状。$B$ 为训练 Batch，$d_F$ 需由实际 Florence Encoder 输出检查。

</div>


# 分支一：Florence-2 语言定位

## 语言规范化与 Phrase Grounding

采用预训练 `microsoft/Florence-2-large-ft` 作为语言视觉主干。对于指令 `Grasp the handle of the mug.`，测试两种输入：原始抓取指令，以及只保留被指对象/部件的短语 `the handle of the mug`。这一步仅做确定性的语言格式转换，**不能读取 GT 目标来改写测试指令**。

记 Florence 的多模态编码为 $\mathcal F_{\phi}^{\mathrm{enc}}$，短语定位解码和后处理为 $\mathcal F_{\phi}^{\mathrm{ground}}$： $$\begin{aligned}
H_T^F &= \mathcal F_{\phi}^{\mathrm{enc}}(\bar I,T),\\
B_T &= \mathcal F_{\phi}^{\mathrm{ground}}(\bar I,T),\nonumber\\
z_T &= \operatorname{Pool}(H_T^F)\in\mathbb{R}^{d_F}.
\end{aligned}$$ $B_T=(x_1,y_1,x_2,y_2)$ 为候选框；$z_T$ 可首先实现为有效 Encoder Token 的 Masked Mean Pooling，然后经过 LayerNorm 与线性层。**这是建议的特征抽取方式，而不是官方 Florence 接口保证会返回名为 `text_embedding` 的字段。**实际应检查对应 Transformers 版本、有效 Token 掩码、图像与文本 Token 排列、$d_F$，并在同图改变 Prompt 时验证 $z_T$ 确实变化。

Florence 生成框通常需要离散 Token 解码和坐标后处理，因此本文默认 $B_T$ 与 $z_T$ 均在 `torch.no_grad()` 下产生，并冻结 $\phi$。后续梯度*不经过*框生成过程。可针对每个 `(image_id,prompt_id)` 缓存 $(B_T,z_T)$。

## 候选框转换为软空间先验

若硬裁切到 $B_T$ 范围，模型在 Florence 误定位时无法恢复。为降低此问题，将候选框软栅格化到 $128\times128$ 特征网格。对网格中心 $u=(u_x,u_y)$，将候选框坐标变换到同一网格后，定义 $$\begin{aligned}
R_T(u)={}&\operatorname{sigmoid}\!\left(\frac{u_x-x_1}{\tau}\right)
            \operatorname{sigmoid}\!\left(\frac{x_2-u_x}{\tau}\right)\\
          &\cdot\operatorname{sigmoid}\!\left(\frac{u_y-y_1}{\tau}\right)
            \operatorname{sigmoid}\!\left(\frac{y_2-u_y}{\tau}\right).
\end{aligned}$$ 该函数在框内接近 1，边界平滑，在框外逐渐衰减。$\tau$ 是以网格像素计的边界平滑尺度，初始设为 $3$；$R_T$ 是离散框的确定性空间变换，*不是通过生成式框反向传播的梯度通路*。当输出为空框或无效框时，令 $R_T\equiv1$，避免后续模型彻底失效，同时统计定位失败率。训练时以约 $10\%$ 概率强制令 $R_T\equiv1$，学习对先验错误的鲁棒性。

## Florence 预检及不通过时的处理

在训练之前抽取 50–100 条不同类别、不同部件的指令，至少保存：原图、Prompt、Florence 候选框、GT 部件 Mask、框是否覆盖目标、目标物体/部件是否正确。若预测结果经常只覆盖整件物体而非指定部件，**仍可把框作为弱对象级先验**，但论文不得声称 Florence 已准确完成部件级定位。若 $z_T$ 对不同 Prompt 几乎不敏感，优先核查提取位置与任务 Token，而不是直接增加训练轮数。可临时用经过验证的 Token 级编码平均作为备选，不可虚构 Florence 原生输出接口。

# 分支二：DINOv2 稠密视觉几何特征

## Patch 编码与空间重建

使用冻结 DINOv2-S/14 的视觉 Transformer。标准 $448\times448$ 输入且 Patch Size 为 14，对应 $32\times32$ Patch，去除 CLS Token 后： $$P_I=\operatorname{Reshape}\bigl(\mathcal D_{\psi}(\bar I)_{\mathrm{patch}}\bigr)
\in\mathbb{R}^{32\times32\times384}.$$ 使用轻量适配器 $f_{\mathrm{adapt}}$：$1\times1$ 卷积将通道由 384 投影到 128，再 4 倍双线性上采样，两层 $3\times3$ 卷积提取局部特征： $$F=f_{\mathrm{adapt}}(P_I)
=\operatorname{Conv}_{3\times3}^{(2)}
\!\left(\operatorname{Up}_{\times4}\bigl(\operatorname{Conv}_{1\times1}(P_I)\bigr)\right).$$ 因此 $F\in\mathbb{R}^{128\times128\times128}$。卷积层可加入 GroupNorm 和 GELU；DINO 的原始参数冻结，适配器参数可训练。这一设计比让 DINO 直接输出低分辨率热力图更有利于局部抓取中心定位，但 $128$ 的输出分辨率仍带来约 $448/128=3.5$ 个工作画布像素的离散化步长，后续可通过局部插值缓解。

## 缓存与几何增强的一致性

对冻结 DINO，可按图片 ID 缓存 FP16 的 $P_I$。单张图的原始 Patch 缓存约 $384\times32\times32\times2=786432$ 字节（约 $0.75$ MiB），$30,000$ 张不同图片约 $22$ GiB，未计元数据与其他缓存。Florence 的 $z_T$ 则按*图文对*缓存，而不是按图片缓存，因为不同指令需有不同的文本条件。

注意：若用预缓存的 Patch/框，*随机旋转、随机 Crop 或几何形变*会造成图像、框、Mask、抓取标签与特征不再对齐。第一版建议只做一致的颜色类增强，或在增强后重新运行编码器；不能仅对原始 RGB 执行随机旋转而继续复用旧特征。

# 可训练分支：部件语义与抓取几何

## Part-Aware Grounding Head：指令决定“抓哪里”

将 Florence 条件向量 $z_T$ 投影为两组 128 维通道调制参数： $$(\gamma_T,\beta_T)=\operatorname{MLP}(z_T),\qquad
\gamma_T,\beta_T\in\mathbb{R}^{128}.$$ 对每个空间位置 $u$ 的 DINO 稠密特征 $F(u)$ 执行 FiLM 式调制： $$F_T(u)=F(u)\odot(1+\gamma_T)+\beta_T.$$ 这里 $\odot$ 是逐通道乘积；$(\gamma_T,\beta_T)$ 沿空间维广播。再由两个 $3\times3$ 卷积及末端 $1\times1$ 卷积生成一个**尚未加入 Florence 框先验的原始定位 Logit 图**： $$\begin{aligned}
\tilde a_T(u)&=f_{\mathrm{part}}(F_T)(u),\nonumber\\
a_T(u)&=\tilde a_T(u)+\alpha\log\bigl(R_T(u)+\epsilon\bigr),\nonumber\\
A_T(u)&=\operatorname{sigmoid}\bigl(a_T(u)\bigr).
\end{aligned}$$ 其中 $\alpha=0.5,\epsilon=10^{-3}$ 仅作为初始值；其有效范围需要在验证集上确定。**保留 $\tilde a_T$ 非常重要：**我们希望模型自己学习文本差异，而不仅靠预训练框在两个不同指令下天然不同。

## 部件 Mask 监督

若数据包含可靠对齐的目标/部件掩码 $M_T$，将其最近邻缩放至 $128\times128$，并以 BCE 与 Dice Loss 监督： $$\mathcal{L}_{\mathrm{mask}}=\operatorname{BCE}(A_T,M_T)
+\bigl(1-\operatorname{Dice}(A_T,M_T)\bigr).$$ 对于只具有*对象级 Mask*、但语言描述*部件级目标*的样本，不能把对象 Mask 假装成部件真值。正确处理是记录监督粒度、对不匹配样本禁用该损失，或另行作为对象级消融。测试时不能把 GT Mask 输入网络。

## Geometry Head：视觉决定“怎么抓”

几何头直接作用于 $F$，**不接收 $z_T$ 或语言先验**： $$(Q_g,\hat s,\hat c,\hat w,\hat h)=f_{\mathrm{geo}}(F).$$ 输出通道解释如下：$Q_g(u)\in[0,1]$ 为图像位置 $u$ 的可抓取性分数；$\hat s,\hat c$ 为抓取方向；$\hat w,\hat h$ 为矩形的预测宽高。位置分数用 Sigmoid，宽高用 Softplus 以确保非负，方向可用归一化的二维向量。

平行夹爪对 $180^\circ$ 旋转通常具有等价性，直接回归 $\theta$ 会在角度边界发生不连续。采用双角度参数化： $$\begin{aligned}
s&=\sin(2\theta),\qquad c=\cos(2\theta),\nonumber\\
\hat\theta(u)&=\tfrac12\operatorname{atan2}(\hat s(u),\hat c(u)).
\end{aligned}$$ 需要严格核对数据集中*矩形宽、夹爪开口方向、旋转角正负号*的定义。不能仅凭常见抓取文献习惯决定某个边长对应哪个物理方向。

## 多抓取标注与目标热力图

对同一个当前指令的有效抓取中心 $(x_k,y_k)$，生成多峰目标热力图 $$H_T(u)=\max_{k\in\mathcal G_T}
\exp\left(-\frac{\|u-u_k\|_2^2}{2\operatorname{sigmoid}a_k^2}\right).$$ 对图像中*所有已确认可用的正向抓取标注*，构造场景级并集热力图 $H_{\mathrm{all}}$，监督与语言无关的 $Q_g$。这里必须区分*真正完整的场景抓取集合*与*只收集到当前指令的局部标注*：缺失的有效抓取不能直接当作负样本。若只能得到部分标注，应在已确认有效点上做正向稀疏监督，或说明目前只用了近似并集，避免把未标注区强制归零。

## 分数融合与五参数解码

两个预测分支在像素网格上进行乘性组合： $$\begin{aligned}
S_T(u)&=Q_g(u)\,A_T(u),\nonumber\\
u^*&=\arg\max_{u}S_T(u),\nonumber\\
\hat G_{\mathrm{grid}}&=\bigl(u_x^*,u_y^*,\hat w(u^*),\hat h(u^*),\hat\theta(u^*)\bigr).
\end{aligned}$$ $u^*$ 是离散网格坐标，其 $x,y,w,h$ 需通过前述变换 $\mathcal T^{-1}$ 换算回原图坐标。若采用含 Padding 的等比缩放，注意中心位置与宽高要分别换算。由于 $\arg\max$ 不可微，训练不对最终采样算子直接反传，而是通过空间 $S_T$ 的热力图监督及在 GT 正样本附近的几何回归训练各头；$\arg\max$ 仅用于推理。

# 核心创新：同图异指令 Prompt-Swap Ranking

## 为什么需要额外的反事实约束

考虑同一张图像存在刀柄与叉子颈部两个可抓取区域，语义指令分别为 $T_a$ 与 $T_b$。普通抓取热力图训练可能因视觉显著性或数据偏置而让模型总是聚焦相同位置。我们需要直接检验：*固定图像，只改变语言，学习到的空间响应是否真正转移到对应部件？*

## 训练样本筛选：先解决伪负例问题

构造有效指令对 $(T_a,T_b)$ 时推荐同时检查：

1.  两条 Prompt 来自*同一图像或严格同一场景*，且有可靠的不同目标/部件 ID。

2.  指令对应 Mask 的重叠较低，例如初始阈值 $\operatorname{IoU}(M_a,M_b)<0.1$；若无可靠 Mask，可采用 GT 抓取区域与中心距离等保守替代条件。

3.  两条指令各自至少存在一处有效的目标抓取位置 $u_a,u_b$；这些位置足够分离，避免同一部件的等价指令被当成负对。

4.  不对同义改写（例如 `grasp the mug handle` 和 `hold the cup by its handle`）构造互斥负样本。

以上阈值是初始工程策略，必须根据真实标签分布检查。如果符合条件的配对稀少，**Prompt-Swap 应降为可选消融**，不能通过任意替换语句造出错误标签。

## 排序损失及其梯度路径

对同一图像提取一次 DINO 特征 $F$，分别输入 $T_a,T_b$ 得到 $\tilde a_a$ 与 $\tilde a_b$。要求在 A 的有效抓取中心 $u_a$，A 指令得分高于 B 指令；在 B 的有效中心 $u_b$ 反之。采用平滑边界损失： $$\begin{aligned}
\mathcal{L}_{\mathrm{swap}}
={}&\operatorname{softplus}\bigl(m-\tilde a_a(u_a)+\tilde a_b(u_a)\bigr)\nonumber\\
&+\operatorname{softplus}\bigl(m-\tilde a_b(u_b)+\tilde a_a(u_b)\bigr).
\end{aligned}$$ $m=0.2$ 为初始 Margin。使用的是**添加 Florence Box Prior 之前**的原始 Logit $\tilde a$，不是含先验的 $a$ 或 $A_T$。否则，Florence 在两个指令下已经生成不同框就可能让损失自动变小，难以证明我们自己的部件定位头学会了语言差异。

**梯度路径：**$\mathcal{L}_{\mathrm{swap}}\rightarrow\tilde a\rightarrow f_{\mathrm{part}}\rightarrow\mathrm{MLP}(z_T)$，并根据是否冻结 Adapter 进入 $f_{\mathrm{adapt}}$；**不会**穿过 Florence-2 的生成式 Box 或冻结主干。由于 $Q_g$ 不依赖语言，Prompt-Swap 特别适合作为*语义选择质量*的验证手段，而非几何分支的直接监督。

# 损失函数与训练目标构造

## 目标热力图与场景可抓取性

定义 $H_T$ 为当前指令多中心热力图、$H_{\mathrm{all}}$ 为可靠的已标注场景级抓取热力图。采用 Focal 风格的中心热力图监督： $$\mathcal{L}_{\mathrm{score}}=
\operatorname{Focal}(S_T,H_T)
+\lambda_u\operatorname{Focal}(Q_g,H_{\mathrm{all}}).$$ 实现时需统一 Heatmap Focal 的软标签定义，例如只将高斯峰值置为正样本，其余位置按高斯权重抑制负例；同一图像存在多个有效中心时，都应被保留。若 $H_{\mathrm{all}}$ 不完整，不应把未知区域当作已验证的不可抓取区域，可只对可靠像素启用该监督。

## 方向与尺寸回归

定义 $\mathcal P_T$ 为当前指令所有被采样的正抓取中心位置，$s_k=\sin2\theta_k,c_k=\cos2\theta_k$。在每个正样本中心计算 $$\begin{aligned}
\mathcal{L}_{\mathrm{reg}}
=\frac{1}{|\mathcal P_T|}\sum_{u\in\mathcal P_T}
\Big[&\ell_{\mathrm{SL1}}(\hat s(u),s_u)
+\ell_{\mathrm{SL1}}(\hat c(u),c_u)\nonumber\\
&+\ell_{\mathrm{SL1}}(\hat w(u),w_u)
+\ell_{\mathrm{SL1}}(\hat h(u),h_u)\Big].
\end{aligned}$$ 如果相同网格位置存在多个朝向、不同宽高的有效抓取，不要直接平均所有标注的角度或矩形；可以用最近 GT 的一致匹配，或在多个 GT 中选择回归损失最小的一项，并在实验中说明。当前模型是*单峰每像素角度回归*，复杂场景多模态抓取角度可能是其局限。

## 总体损失与建议初值

$$\boxed{\mathcal{L}=\mathcal{L}_{\mathrm{score}}+
\lambda_m\mathcal{L}_{\mathrm{mask}}+
\lambda_r\mathcal{L}_{\mathrm{reg}}+
\lambda_s\mathcal{L}_{\mathrm{swap}}.}$$ 初始权重建议 $\lambda_u=0.5,\lambda_m=1.0,\lambda_r=2.0,\lambda_s=0.2$。这些都是**待调参数而非实验确定值**。训练第一阶段可设 $\lambda_s=0$，先学会正确抓取和部件定位；第二阶段在合法指令对上开启 $\mathcal{L}_{\mathrm{swap}}$。对缺失可靠 Mask、场景并集、Swap 配对的样本，需*显式关闭其对应损失*，并在训练日志记录各损失参与的有效样本数，避免不同实验实际上使用不同监督数据却声称公平比较。

# 数据适配、训练代码与单卡资源

## 首先解决数据映射，不能直接假设目录一致

Grasp-Anything++ 提供语言指令、正向/负向抓取标签及部件 Mask；RGB 图片来自对应的 Grasp-Anything 基础数据。官方 LGD 项目可复用矩形读取和评价逻辑，但公开数据发布目录与原代码路径命名未必一致。

第一天应解析真实标注结构，统一形成自己的 Manifest，一行至少包含：`image_id / scene_id / image_path / prompt_id / prompt / object_id / part_id / mask_path / grasp_list / split`。随后随机挑选不同类别的样本，画出*原图、指令、Mask、所有 GT 抓取矩形*，人工检查至少几十例。尤其确认原始抓取标签的第一列是否是非矩形参数、角度是否需要度数到弧度和正负号转换，切勿直接按前五列读取。

## 按场景划分以防数据泄漏

所有属于同一图像/场景的 Prompt 必须进入同一个 Train/Val/Test 集合；同一个场景的不同语言不能跨集合。若数据集提供官方 Seen/Unseen 划分，优先遵循；若使用自定义小子集，必须报告样本数、场景数、划分规则与是否覆盖未见类别。Prompt-Swap 配对只能在训练分区内部构造。缓存文件名包含模型版本、Processor 版本、图像几何变换版本、图片 ID、Prompt ID，确保换模型或换预处理后不会误用旧缓存。

## 最小可运行模块接口

推荐工程分为四层：**数据层**负责对应关系、Mask 和抓取目标构建；**冻结特征层**负责 Florence 的候选框与 $z_T$、DINO Patch；**可训练模型层**负责 Adapter、Part Head、Geometry Head；**训练与评价层**负责各项 Loss、解码、矩形 IoU 与可视化。

<div id="tab:apis">

| 接口               | 预期行为与单元测试                      |
|:-------------------|:----------------------------------------|
| `load_sample`      | 图像、Prompt、Mask、全部 GT 能一致读取  |
| `florence_ground`  | 返回 $B_T,z_T$，记录空框和 Prompt 差异  |
| `dinov2_encode`    | Patch $[B,384,32,32]$；不含 CLS         |
| `PaGGraspHeads`    | 返回 raw Logits、$A_T$、$Q_g$、方向尺寸 |
| `decode_top1`      | 得到 $[B,5]$，坐标正确恢复原图          |
| `paired_swap_loss` | 正确筛选合法 Pair；梯度进入 Part Head   |
| `evaluate`         | Rotated IoU、角度误差、两指令联合成功   |

建议的可测试接口与关键断言。

</div>


## RTX 3090（24GB）默认配置

统一画布 $448\times448$、输出网格 $128\times128$、特征通道 128、AdamW（初始学习率 $3\times10^{-4}$、Weight Decay $10^{-2}$）、Cosine Scheduler、AMP FP16、梯度裁剪 1.0；轻量头训练初始 Batch Size 16，必要时降至 8 并采用梯度累积。计划总训练 $15$–$25$ Epoch，但应根据验证集早停；不同消融需要匹配*实际优化步数与训练样本*。

**估算并非实测：**若冻结两大主干并离线缓存，轻量任务头训练通常比全模型微调负担更小；但 Florence 的特征生成与数据解压可能成为时间瓶颈。必须在真实 3090 上记录峰值显存、100 Iteration 的训练耗时与推理吞吐后，决定数据量和最终 Batch。LoRA 微调 Florence 为**可选后续工作**，不纳入七天默认承诺。

# 逐阶段训练方案与具体伪代码

## Stage 0：第一天验证“能不能做”

1.  下载必要的图像、指令、正向抓取标注、Part Mask；核对实际文件名和元数据结构。

2.  建立小型真实样本子集，叠加可视化 GT 抓取矩形和 GT Mask，确认坐标与语义正确。

3.  对 50–100 条指令运行 Florence，检查是否能定位指定对象/部件，并测试改变语言后 $z_T$ 是否变化。

4.  运行 DINO Patch Shape Test；测试同一坐标系下 $B_T,M_T,P_I$ 的对齐情况。

若上述任一环节失败，**不开始大规模训练**；优先修复数据与 API。该阶段的产物应该是可重复的数据检查脚本及若干可视化，而不是未经验证的精度。

## Stage 1：基础抓取定位训练

对每条 $(I,T)$：从缓存提取 $P_I,z_T,B_T$；前向计算 $(\tilde a_T,A_T,Q_g,\hat s,\hat c,\hat w,\hat h)$；由当前指令的所有 GT 构造 $H_T$，由有效场景标注构造可用的 $H_{\mathrm{all}}$，并计算 $\mathcal{L}_{\mathrm{score}},\mathcal{L}_{\mathrm{mask}},\mathcal{L}_{\mathrm{reg}}$；反向仅更新 Adapter 与两个 Head。

这一阶段要保存：训练/验证损失曲线、可视化（GT vs Pred）、不同 Prompt 对应的语义图、输出矩形方向的检查样例。训练正确性的重要信号不是单看 Loss 是否降低，而是模型至少能在同图不同指令下产生可解释的区域变化。

## Stage 2：Prompt-Swap 对齐训练

在 Stage 1 的相同初始化基础上，再构造合法同图指令对，添加 $\mathcal{L}_{\mathrm{swap}}$，并保持其余配置、样本量和更新步数一致。实验公平性可采取：从*同一个 Stage 1 Checkpoint*出发，一份模型继续训练但 $\lambda_s=0$，另一份继续训练且 $\lambda_s>0$，两者均运行相同步数。这样才能将差异归因于 Prompt-Swap，而非额外训练时长。

## 算法概要

**算法 1：PaG-Grasp 训练与推理（概念伪代码）**

1.  **数据：**取一批带有效标注的 $(I,T,M_T,\mathcal G_T)$；可选地取一批相同图像下的可靠 $(T_a,T_b)$。

2.  **冻结主干：**$P_I\leftarrow\mathcal D_{\psi}(I)$；$(B_T,z_T)\leftarrow\mathcal F_{\phi}(I,T)$，二者均不构建梯度。

3.  **可训练前向：**$F\leftarrow f_{\rm adapt}(P_I)$，$A_T\leftarrow f_{\rm part}(F,z_T,R_T)$，$(Q_g,\bm G_{\rm geo})\leftarrow f_{\rm geo}(F)$。

4.  **训练：**构造 Mask、热力图与回归标签，计算式 <a href="#eq:totalloss" data-reference-type="eqref" data-reference="eq:totalloss">[eq:totalloss]</a>；若有合法 Pair，则计算式 <a href="#eq:swap" data-reference-type="eqref" data-reference="eq:swap">[eq:swap]</a>；更新轻量模块。

5.  **推理：**$S_T\leftarrow A_TQ_g$，取 $u^*=\arg\max S_T$，读取位置处的几何分量，恢复原图 $(x,y,w,h,\theta)$。

# 实验设计、指标及应当回答的问题

## 四组消融：每组模型究竟差在哪里

为了回答“VLM 语义是否有用”“Mask 是否有用”“解耦是否有用”“Prompt-Swap 是否有用”，建议四组：

<div id="tab:ablation">

| 代号 | 方法                         | Mask | 解耦 | Swap |
|:----:|:-----------------------------|:----:|:----:|:----:|
|  A   | Florence+DINO 普通融合抓取头 |  –   |  –   |  –   |
|  B   | A + 可监督部件分支           |      |  –   |  –   |
|  C   | B + 独立几何分支             |      |      |  –   |
|  D   | C + 先验前 Prompt-Swap       |      |      |      |

主要消融配置；所有结果必须来自同一划分与训练预算。

</div>


A 中仍须输入同样的 Florence 条件向量，不能把它偷偷改为 Image-only Baseline；否则结果会同时混入“使用文本”与“加入 Mask”等多个差异。B 可以在共享文本条件特征上添加 Mask 辅助头而仍由共享抓取预测输出角度、尺寸；C 才将几何预测严格改为仅依赖视觉特征。D 则只加入成对排序损失。这样每一行都有明确的控制变量。

## 核心评价指标

主指标沿用常见矩形抓取判断：预测抓取与任一有效 GT 的*旋转矩形 IoU*超过 $0.25$，且夹爪方向在 $\pi$ 等价意义下的误差小于 $30^\circ$，即 $$\begin{aligned}
\operatorname{Success}(\hat G,\mathcal G_T)
&=\mathbb{I}[\exists G_k:\ C_k],\nonumber\\
C_k&=(\operatorname{IoU}_{\rm rot}(\hat G,G_k)>0.25)\nonumber\\
&\qquad\land(\Delta\theta(\hat\theta,\theta_k)<30^\circ).
\end{aligned}$$ 其中角度差按 $\pi$ 周期取最小值；阈值和矩形方向 conventions 最终必须以官方评估实现核验为准。辅助指标：部件 Grounding IoU、抓取中心定位误差、相同图像的两指令*同时*命中各自 GT 的 Paired Grasp Success，以及可选的单张推理延迟。

## 诊断性实验与可视化

- **GT Box（Oracle）与 Florence Predicted Box：**在验证集中做两种输入，以分解“语言定位失败”与“几何抓取失败”的贡献；*Oracle 仅供诊断，不属于真实推理结果*。

- **Box Prior 消融：**令 $R_T\equiv1$，验证软先验是否真的有效；若结果变化不大，不能过度强调先验创新。

- **Prompt-Swap 可视化：**同图展示两条 Prompt、两个 $\tilde a_T$、两个 $A_T$、预测抓取矩形及对应 GT。

- **失败案例：**区分对象/部件定位错误、角度回归错误、多个有效抓取模式冲突，以及数据标注不一致。

在测试集规模不足、训练数据仅为子集时，不应将数值直接与使用全量数据和完全不同预算训练的论文结果做等价 SOTA 比较。

# 七天实施里程碑与失败回退

<div id="tab:plan">

| 日期 | 必须交付的内容                              |
|:-----|:--------------------------------------------|
| D1   | 样本 Manifest、GT 可视化、Florence 定位抽检 |
| D2   | $B_T,z_T,P_I$ 特征抽取与完整推理            |
| D3   | Baseline 训练、Loss 曲线与首批验证结果      |
| D4   | 解耦结构训练，A/B/C 三组公平消融            |
| D5   | 可靠 Prompt Pair、D 组结果与最终分析        |
| D6   | 方法图、对比图、两页英文 CVPR 初稿          |
| D7   | 代码可复现，官方样式编译及提交              |

七天实施里程碑。D2 跑通推理，D5 冻结模型结构。

</div>


**风险一：Florence 无法稳定定位部件。**将框定位作为弱空间先验，降低 $\alpha$ 或令 $R_T\equiv1$，先验证学习到的 $z_T$ 是否足以驱动目标位置变化；不得用 GT Box 代替最终预测。

**风险二：部件 Mask 无法与 Prompt 对齐。**停用 $\mathcal{L}_{\mathrm{mask}}$，优先训练 $S_T$ 的抓取中心监督；在论文中如实注明未使用可靠的部件监督。

**风险三：同图可靠指令对太少。**只保留独立双分支结构，把 Prompt-Swap 作为尚未满足数据前提的备选创新，不要生成虚假负例。

**风险四：Florence Encoder 特征提取不稳定。**首先固定 Transformers 版本并单独编写 Feature Extractor 测试；即使只剩生成候选框，也可结合已经验证的文本条件特征做几何头，但这会改变方法配置，论文须如实更名或披露。

**风险五：训练不收敛或角度无意义。**首先检查 GT 坐标、角度正负号、宽高约定、输出反变换与 Heatmap 的峰位置；这些错误比“模型不够大”更有可能造成系统性的失败。

# 工程验收、常见 Bug 与可复现记录

## 必须通过的五组单元测试

1.  **坐标往返：**随机生成合法的旋转矩形，在原图、工作画布、输出网格之间转换并逆转换。中心与宽高的往返误差应在预设数值容限之内；对角度同时验证 $\theta$ 与 $\theta+\pi$ 的等价关系。

2.  **多标注可视化：**对同一 Prompt 的全部有效 GT 逐一画框，观察矩形中心、短长边及旋转是否与图像真实夹爪位置相符；数据抽检不通过禁止正式训练。

3.  **Prompt 条件测试：**固定图片，比较两条不同指令的 $z_T$、$\tilde a_T$、$A_T$。若定位图完全相同，应检查 Encoder Token 提取路径、Prompt 缓存 Key 与 FiLM 参数是否实际参与计算。

4.  **梯度流测试：**单批随机数据执行 `backward()`；确认 Adapter、FiLM 和两个 Head 存在非空且有限的梯度；确认 Florence 与 DINO 参数无梯度且不进入优化器。

5.  **Prompt-Swap 方向测试：**构造一个两处空间位置的人工样例，手动设置满足/违反排序条件的两组 Logit，检查式 <a href="#eq:swap" data-reference-type="eqref" data-reference="eq:swap">[eq:swap]</a> 的大小与梯度方向是否符合预期。

## 训练日志与结果清单

每次实验应保存 `config.yaml`、Git Commit、随机种子、图像/场景/指令数量、有效 Mask 比例、Swap Pair 数量、模型版本与缓存版本。至少记录总损失与各项损失曲线、主评价指标、Paired Success、最优 Checkpoint、实际显存峰值及样本吞吐。

用于论文的定性图必须包含*预测失败*的样例，不能只挑成功图片；所有模型的测试结果应由同一评价脚本运行，避免角度约定或旋转 IoU 实现不一致。最后统一输出包含预测框、对应 GT、Prompt 和运行配置的可追溯记录。

**最低成功验收：**即使自定义模块没有提高主指标，也应交付至少一组正确训练的语言条件模型、可视化、消融记录及失败解释；不应为了宣称创新有效而隐瞒反例。完整性是本次技术测试的重要目标。

# 成果定位与最终投稿注意事项

该方案具备清晰、可实现的数学定义，也对每个数据依赖与不可微环节给出核验方法。但**没有在此文件中宣称网络已经训练成功、创新已经提升精度或实际算力开销已经验证**。两页英文正式投稿应从本长版压缩，只保留：任务动机、总图、关键网络公式、Prompt-Swap Loss、一张消融表、少量同图异指令对比，以及可复现代码链接。

本文件使用*CVPR 双栏相容预览样式*便于阅读和布局，**并非官方 CVPR Author Kit 的原始 `cvpr.sty`**。正式提交时应替换成官方模板，核对英文 PDF 总页数（含参考文献）不超过两页。本文是**中文内部技术设计稿**，无需受两页篇幅限制。

# 参考资料

LaTeX 源码中的 refs.bib；下方附主要论文链接。
