"""One-column vector diagram for the official CVPR paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig,ax=plt.subplots(figsize=(3.25,1.35));ax.set_xlim(0,10);ax.set_ylim(0,3.2);ax.axis('off')

def box(x,y,w,label,color):
 ax.add_patch(FancyBboxPatch((x,y),w,.62,boxstyle='round,pad=0.08',facecolor=color,edgecolor='#344054',linewidth=.6))
 ax.text(x+w/2,y+.31,label,ha='center',va='center',fontsize=7)

def arrow(a,b,c,d):ax.add_patch(FancyArrowPatch((a,b),(c,d),arrowstyle='-|>',mutation_scale=7,color='#475467',linewidth=.7))
box(.05,1.32,1.15,'RGB','#e9f0ff')
box(.05,.22,1.15,'Prompt','#e8f8f2')
box(1.52,2.18,1.45,'DINOv2','#e9f0ff')
box(3.36,2.18,1.45,'Adapter $F$','#e9f0ff')
box(5.28,2.18,1.38,'Geometry $Q_g$','#e9f0ff')
box(1.52,.22,1.45,'Florence-2','#e8f8f2')
box(3.36,.22,1.45,'$z_T, R_T$','#e8f8f2')
box(5.28,.22,1.38,'Part $A_T$','#e8f8f2')
box(7.10,1.32,1.15,'$S_T=Q_gA_T$','#fff3dc')
box(8.60,1.32,1.32,'Grasp $G$','#fff3dc')
for a,b,c,d in [(1.2,1.7,1.52,2.45),(1.2,1.55,1.52,.53),(1.2,.5,1.52,.5),(2.97,2.49,3.36,2.49),(4.81,2.49,5.28,2.49),(2.97,.53,3.36,.53),(4.81,.53,5.28,.53),(6.66,2.49,7.1,1.7),(6.66,.53,7.1,1.53),(8.25,1.63,8.6,1.63)]:arrow(a,b,c,d)
fig.savefig('paper/pipeline.pdf',bbox_inches='tight',pad_inches=.02)
