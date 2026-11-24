from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
CJK = fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':CJK,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
fig,ax=plt.subplots(figsize=(19,7.65),dpi=190)
ax.set(xlim=(0,28),ylim=(0,11.3)); ax.axis('off'); fig.patch.set_facecolor('white')
colors={'src':('#F5F7F9','#A5AFB9'),'vlm':('#EEE7F7','#9068BC'),
'vit':('#E4EEF9','#568CBF'),'data':('#F7F7F9','#8F9BAB'),
'sem':('#E5F4EA','#27986A'),'geo':('#FFF0DC','#CE9042'),
'final':('#E4F0FC','#3981B9'),'loss':('#FFFFFF','#BCC6CF')}

def node(x,y,w,h,head,sub='',kind='src',size=13):
    fc,ec=colors[kind]
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1,rounding_size=0.19',
                linewidth=1.45,edgecolor=ec,facecolor=fc,zorder=3))
    ax.text(x+w/2,y+h*(.67 if sub else .50),head,fontsize=size,fontweight='bold',
            ha='center',va='center',color='#223247',zorder=4)
    if sub: ax.text(x+w/2,y+h*.30,sub,fontsize=10,ha='center',va='center',color='#536477',zorder=4)

def arrow(x1,y1,x2,y2,color='#758596',rad=0,lw=1.7,dashed=False):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=15,
                connectionstyle=f'arc3,rad={rad}',linewidth=lw,
                linestyle='--' if dashed else '-',color=color,zorder=1))

ax.text(.55,10.79,'PaG-Grasp：部件感知定位与几何解耦抓取检测',fontsize=21,fontweight='bold',color='#142C43')
ax.text(.55,10.30,'冻结预训练 VLM/ViT  →  训练轻量级定位与几何分支  →  输出语言条件化二维抓取矩形',fontsize=11.2,color='#657586')
ax.text(27.35,10.77,'紫/蓝：冻结     绿/橙：训练',ha='right',fontsize=10,color='#576679')

node(.6,7.10,3.30,1.35,'RGB 图像',r'$I\ \ (448\times448)$','src',15)
node(.6,4.64,3.30,1.35,'抓取语言指令',r'$T$: 抓住杯柄','src',14)
node(4.95,7.10,4.05,1.35,'Florence-2-large-ft','短语定位 / 多模态编码','vlm',13)
node(4.95,4.64,4.05,1.35,'DINOv2-S / 14','密集视觉 Patch Tokens','vit',14)
node(10.00,7.10,4.00,1.35,'空间先验 + 条件特征',r'$R_T(u),\ z_T$','data',13)
node(10.00,4.64,4.00,1.35,'Dense Adapter',r'$F:\ 128\times128\times128$','data',14)
node(15.20,7.10,3.90,1.35,'部件感知定位头',r'$A_T(u)=\sigma(a_T(u))$','sem',14)
node(15.20,4.64,3.90,1.35,'几何抓取预测头',r'$Q_g,\ \sin2\theta,\ \cos2\theta,\ w,h$','geo',13)
node(20.18,5.81,3.25,1.45,'空间门控融合',r'$S_T(u)=Q_g(u)A_T(u)$','final',13)
node(24.42,5.81,3.04,1.45,'二维抓取矩形',r'$(x,y,w,h,\theta)$','final',13)

arrow(3.90,7.79,4.85,7.79)
arrow(3.90,7.79,4.85,5.40,rad=.22)
arrow(3.90,5.32,4.88,7.54,rad=-.28)
arrow(9.0,7.79,9.89,7.79)
arrow(9.0,5.33,9.89,5.33)
arrow(14.0,7.79,15.09,7.79)
arrow(14.0,5.33,15.09,5.33)
arrow(13.75,6.03,15.27,7.22,color='#986DBF',rad=-.12)
arrow(19.10,7.79,20.03,6.87,rad=.06)
arrow(19.10,5.33,20.03,6.12,rad=-.08)
arrow(23.43,6.53,24.30,6.53)

ax.plot([.6,27.42],[3.83,3.83],color='#DDE3E9',lw=1.15)
ax.text(.64,3.39,'训练监督与创新约束（仅作用于可训练预测头）',fontsize=12.3,fontweight='bold',color='#44566A')
node(.65,1.43,7.8,1.23,'部件监督 + 目标热力图',r'$\mathcal{L}_{\rm mask}+\mathcal{L}_{\rm target}$','loss',13.1)
node(10.05,1.43,7.50,1.23,'几何质量与抓取回归',r'$\mathcal{L}_{\rm union}+\mathcal{L}_{\rm reg}$','loss',13.1)
node(19.15,1.43,8.15,1.23,'同图异指令 Prompt-Swap（核心创新）',r'$\mathcal{L}_{\rm swap}(\tilde a_a,\tilde a_b)$：先验注入前的定位 Logit','loss',11.8)
ax.text(27.28,.64,'Florence-2 的生成框不参与反向传播；GT 部件 Mask 仅用于训练监督',fontsize=10.5,ha='right',color='#6B7786')
fig.tight_layout(pad=.35)
for ext in ['pdf','svg','png']:
    fig.savefig(ROOT/f'pag_grasp_pipeline_zh.{ext}',dpi=200,bbox_inches='tight',pad_inches=.12)
print('Saved Chinese vector pipeline')
