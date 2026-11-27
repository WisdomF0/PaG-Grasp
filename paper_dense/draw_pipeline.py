"""Dense PaG-Grasp with an optional, training-only relative-depth branch."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch

fig,ax=plt.subplots(figsize=(4.9,2.5))
ax.set_xlim(0,8.5);ax.set_ylim(0,4.1);ax.axis('off')

def box(x,y,w,h,label,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',
                                facecolor=color,edgecolor='#3b4652',lw=.9))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=8.9)

def arrow(start,end,color='#3b4652',style='-|>'):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=8,lw=1.1,color=color))

box(.1,1.65,1.25,.8,'RGB + text','#f3f5f8')
box(1.7,2.77,1.4,.75,'Florence-2\nz, box','#d7e9fb')
box(1.7,1.15,1.4,.75,'DINOv2\npatches','#d7e9fb')
box(3.48,1.15,1.45,.75,'Visual\nadapter','#e9f3df')
box(5.26,2.7,1.35,.75,'Semantic\nA$_T$','#fff0cc')
box(5.26,1.36,1.35,.75,'Geometry\nQ$_g$, pose','#fff0cc')
box(7.05,2.05,1.25,.85,'Fusion\n$S_T=A_TQ_g$','#f8dfde')
box(5.26,.12,1.35,.73,'Depth head\ntrain only','#e9f3df')
box(7.03,.12,1.27,.73,'Relative depth\npseudo-label','#f0e4f6')
arrow((1.4,2.15),(1.7,3.1));arrow((1.4,1.9),(1.7,1.5))
arrow((3.15,1.52),(3.48,1.52))
arrow((3.15,3.15),(5.26,3.08))
arrow((4.97,1.7),(5.26,3.04));arrow((4.97,1.53),(5.26,1.73))
arrow((6.66,3.07),(7.05,2.64));arrow((6.66,1.75),(7.05,2.26))
arrow((4.97,1.35),(5.26,.5),color='#518242')
arrow((7.0,.49),(6.7,.49),color='#76528b')
fig.tight_layout(pad=.1);fig.savefig('pipeline.pdf',bbox_inches='tight')
