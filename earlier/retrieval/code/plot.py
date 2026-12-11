"""Generate the two-panel decision and cost figure from the verified aggregates."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]
R=D/'results'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8,'font.family':'DejaVu Sans',
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
 'axes.labelcolor':'#182F42','text.color':'#182F42','xtick.color':'#182F42','ytick.color':'#182F42'})
df=pd.read_csv(R/'budget.csv').query("stratum=='hard' and scale==1")
fig,(a,b)=plt.subplots(1,2,figsize=(7.05,3.21),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.092,right=.957,top=.848,bottom=.265,wspace=.45)
for ax,title in [(a,'A   Recovering reversed comparisons'),(b,'B   Cost of a 25% request')]:
    ax.set_title(title,weight='bold',loc='left',fontsize=9,pad=12)
    ax.tick_params(length=2,pad=3)
    ax.set_axisbelow(True)
colors=['#00766F','#B4502A','#365D9E','#707B83','#855188']
styles=['-','--','-.',':',(0,(4,2))]
names=['Paired width','Disagreement','Separate priority','Random','Separate bounds']
for m,col,ls,mk,lab in zip(['paired','disagreement','separate_priority','random','marginal'],colors,styles,['o','s','^','x','D'],names):
    d=df[(df.panel=='AMOS')&(df.method==m)].sort_values('pct')
    assert len(d)==7
    a.plot(d.pct,d.coverage*100,color=col,label=lab,ls=ls,lw=1.55 if m=='paired' else 1.12,
        marker=mk,ms=3.7 if m=='paired' else 3,mfc=col if m=='paired' else 'white',mew=.85,zorder=6 if m=='paired' else 3)
a.set(xlim=(-2,102),ylim=(-2,103),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100],
      xlabel='Mixed blocks requested (%)',ylabel='AMOS22 units certified (%)')
a.grid(axis='y',color='#DCE5E8',linewidth=.6)
a.axvline(25,ls='--',lw=.75,color='#89969B',zorder=0)
a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.295),ncol=2,fontsize=6.65,columnspacing=.95,handlelength=1.9,handletextpad=.42,labelspacing=.22,borderaxespad=0)
d=df.query("method=='paired' and pct==25").set_index('panel').loc[['AMOS','KiTS','MRI','Kvasir']]
y=np.arange(4)
x=d.summary/d.native
v=(d.request+d.reply)/d.native
b.barh(y,x,color='#347783',height=.50,label='Index')
b.barh(y,v,left=x,color='#D9A14D',height=.50,label='Request + reply')
b.axvline(1,color='#283D4B',lw=1.05,ls='--',label='Full crop',zorder=0)
b.set(yticks=y,yticklabels=['AMOS22','KiTS19','Task04','Kvasir'],xlabel='Payload / full reference bytes',ylim=(3.55,-.55))
b.set_xlim(0,max(1.05,max(x+v))*1.28)
for i,val in enumerate(x+v):b.text(val+.014*b.get_xlim()[1],i,f'{val:.2f}',va='center',fontsize=7.3,bbox=dict(facecolor='white',edgecolor='none',pad=.15))
b.legend(frameon=False,loc='upper center',bbox_to_anchor=(.52,-.295),ncol=2,fontsize=6.8,columnspacing=.8,handlelength=1.6,handletextpad=.42,labelspacing=.28,borderaxespad=0)
for fn in (D/'source/figures/retrieval.pdf',D/'qa/retrieval.png'):
    fn.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(fn,dpi=220,bbox_inches='tight',pad_inches=.05)


