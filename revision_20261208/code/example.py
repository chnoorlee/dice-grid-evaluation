"""Illustration chosen after analysis by the first qualifying held-out volume rule."""
from inputs import *
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,'text.color':'#162F45'})
x=pd.read_csv(D/'results/MRI_rows.csv.gz')
x=x[(x.family=='2x2x4')&(x.label==1)&(x.phase==.125)&(x.A=='plain')&(x.B=='residual')]
x=x[(abs(x.exact_a-x.exact_b)>.005000001)&(abs(x.nn_a-x.nn_b)>.005000001)&((x.exact_a-x.exact_b)*(x.nn_a-x.nn_b)<0)]
s=next(s for s in ids[160:] if s in set(x['case']))
row=x[x['case']==s].iloc[0]
with tarfile.open(data/'Task04_Hippocampus.tar') as t:
    image=volume(t,s,False)
    assert nib.aff2axcodes(image.affine)==('R','A','S')
    scan=image.get_fdata()
    ref=volume(t,s,True).get_fdata()==1
one,two=[np.load(D/'predictions'/(m+'.npz'))[s]==1 for m in models[:2]]
center=np.rint(np.argwhere(ref).mean(axis=0)).astype(int)
low,high=np.percentile(scan,[.5,99.5])
fig=plt.figure(figsize=(7.0,6.95),facecolor='white')
fig.text(.045,.956,'A    Anterior hippocampus on the native lattice',weight='bold',size=11)
fig.text(.045,.920,s.split('.')[0]+'   /   1 mm isotropic MRI   /   complete supplied crop',size=9)
colors=['#FDE365','#49D8FF','#FF8F78']
for i,(dim,pl) in enumerate([(1,'Coronal'),(2,'Axial')]):
    for j,(mask,title) in enumerate(zip([ref,one,two],['Reference','Plain','Residual'])):
        pos=[.127+.281*j,.579-.338*i,.268,.288 if i==0 else .323]
        ax=fig.add_axes(pos)
        v=lambda x:np.take(x,center[dim],axis=dim).T
        ax.imshow(v(scan),cmap='gray',interpolation='nearest',origin='lower',vmin=low,vmax=high)
        if j:
            ax.contour(v(mask).astype(float),[.5],colors=[colors[j]],linewidths=1.35)
        ax.contour(v(ref).astype(float),[.5],colors=[colors[0]],linestyles='dashed' if j else 'solid',linewidths=1.0)
        ax.set_axis_off()
        if i==0: ax.set_title(title,pad=4,weight='bold',fontsize=9)
        if j==0: ax.text(-.1,.5,pl,transform=ax.transAxes,ha='right',va='center',rotation=90,fontsize=9,weight='bold')
        if not i and not j:
            ax.plot([1.5,11.5],[2,2],lw=1.8,color='white')
            ax.text(6.5,3.4,'10 mm',color='white',ha='center',fontsize=6.5)
fig.text(.045,.196,'B    Whole-volume Dice and paired margin',weight='bold',size=11)
for k,(name,a,b) in enumerate([('Native',row.exact_a,row.exact_b),('Sampled',row.nn_a,row.nn_b)]):
    y=.148-.042*k
    fig.text(.063,y,name,weight='bold')
    fig.text(.24,y,'Plain  %.4f'%a)
    fig.text(.48,y,'Residual  %.4f'%b)
    fig.text(.77,y,'Gap  %+.4f'%(a-b),weight='bold')
fig.text(.063,.048,'Joint interval   [%+.4f, %+.4f]     •     Unresolved at a 0.005 decision threshold'%(row.joint_lo,row.joint_hi),size=9)
fig.savefig(D/'Supplementary_Figure_S1.pdf',dpi=600,metadata={'CreationDate':None,'ModDate':None})
fig.savefig(D/'qa/hippo.png',dpi=135)
print(s,center,low,high,len(x))
