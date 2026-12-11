from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parents[1]
R=D/'results'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'axes.labelcolor':'#192D3E','text.color':'#192D3E','xtick.color':'#192D3E','ytick.color':'#192D3E'})
fig=plt.figure(figsize=(7.05,4.8))
gs=fig.add_gridspec(2,3,left=.105,right=.987,top=.918,bottom=.128,hspace=.65,wspace=.23,height_ratios=[1.04,1])
ax=fig.add_subplot(gs[0,:])
s=pd.read_csv(R/'phase_means.csv',dtype={'phase':str})
s=s[(s.panel=='MRI')&(s.level=='overall')&(s.family=='2x2x4')&(s['mode']=='factorial')&(s.offset==0)].copy()
for axis,d in enumerate((2,2,4)): s['idx'+str(axis)]=[((int(ph[axis])/8+.5)*d)//1%d for ph in s.phase]
s=s.sort_values(['idx0','idx1','idx2']).drop_duplicates(['idx0','idx1','idx2'])
assert len(s)==16
m=pd.read_csv(R/'means.csv').query("panel=='MRI'").sort_values('dice',ascending=False)
names=m.model.tolist()
rank=np.argsort(np.argsort(-s[['nn_'+k for k in names]].values,axis=1),axis=1)+1
ranks=np.column_stack((np.arange(1,7),rank.T))
for (i,j),q in np.ndenumerate(ranks):
    color='#214A66' if j==0 else ('#D5EAE9' if q==i+1 else '#FFCA94')
    ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=color,edgecolor='white',lw=1))
    ax.text(j,i,str(q),va='center',ha='center',fontsize=8,color='white' if j==0 else '#182938')
ax.set(xlim=(-.5,16.5),ylim=(5.5,-.5))
ax.set_yticks(range(6),[{'se':'SE'}.get(k,k.capitalize()) for k in names])
ax.set_xticks(range(17),['Native']+[''.join(str(int(t)) for t in v) for v in s[['idx0','idx1','idx2']].values])
ax.tick_params(length=0,labelsize=7.3)
ax.set_xlabel('First sampled voxel index on each axis (zero-based)',labelpad=4)
for spine in ax.spines.values(): spine.set_visible(False)
fig.text(.012,.959,'A    Mean Dice rank across distinct sampling patterns',fontsize=9.4,weight='bold')
fig.legend(handles=[Patch(color='#D5EAE9',label='Same rank'),Patch(color='#FFCA94',label='Changed rank')],loc='upper right',bbox_to_anchor=(1,.997),ncol=2,frameon=False,fontsize=7.6,handlelength=1.1,columnspacing=1.0)
fig.text(.012,.484,'B    Decisions by native Dice gap',fontsize=9.4,weight='bold')
c=pd.read_csv(R/'coverage.csv')
for i,(family,name) in enumerate([('2x-2x-4x','AMOS22'),('2x2x4','Hippocampus'),('16x16','Kvasir-SEG')]):
    ax=fig.add_subplot(gs[1,i])
    y=c[(c.family==family)&(c.level=='unit')&(c.delta==.005)&(~c.band.isin(['all','[0,.005]']))]
    assert len(y)==4
    for kind,col,mk,ls,lbl in [('marginal','#526579','s','--','Marginal'),('joint','#00786E','o','-','Joint'),('reverse','#BD5222','^',':','Reversed')]:
        ax.plot(np.arange(4),100*y[kind]/y.rows,marker=mk,ms=4.2,lw=1.3,color=col,linestyle=ls,label=lbl,markerfacecolor='white' if kind=='marginal' else col,clip_on=False)
    ax.set_xticks(range(4),['0.5–2','2–5','5–10','>10'],fontsize=7.3)
    ax.set_yticks([0,25,50,75,100])
    ax.set_ylim(-3,104)
    ax.set_xlim(-.21,3.21)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D9E0E4',linewidth=.5)
    ax.set_title(name,fontsize=8.6,weight='bold',pad=5)
    if i==0: ax.set_ylabel('Comparisons (%)')
    else: ax.tick_params(labelleft=False)
    ax.tick_params(length=2.2,width=.6)
fig.legend(*ax.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.998,.523),ncol=3,frameon=False,fontsize=7.6,handlelength=1.7,columnspacing=1.0)
fig.text(.54,.038,'Absolute native gap in Dice points',ha='center',fontsize=8.3)
out=D/'source/figures'
out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'ranking.pdf',metadata={'CreationDate':None,'ModDate':None})
(D/'qa').mkdir(exist_ok=True)
fig.savefig(D/'qa/ranking.png',dpi=160)

