"""Run from any directory. Source: only the aggregate snapshot in this package."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
P=Path(__file__).resolve().parents[1];D=P/'data';F=P/'figures';F.mkdir(exist_ok=True)
blue,orange,ink,steel,pale,muted='#176882','#B84C29','#122937','#237894','#AAB5C1','#536C7B'
font_manager.findfont('Arial',fallback_to_default=False)
mpl.rcParams.update({'font.family':'Arial','font.size':8.5,'axes.titlesize':9.5,'axes.titleweight':'bold','axes.labelsize':8.5,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':3,'ytick.major.size':3,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white','axes.unicode_minus':True})
def read(fn):return pd.read_csv(D/(fn+'.csv'))
def au(fn):return read('audit_results/'+fn)
def canvas(ht):return plt.figure(figsize=(180/25.4,ht/25.4))
def panel(ax,letter,title):ax.set_title(letter+'   '+title,loc='left',pad=9)
def output(fig,name):
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        b=ax.get_tightbbox(renderer);assert b.x0>=-1 and b.y0>=-1 and b.x1<=fig.bbox.x1+1 and b.y1<=fig.bbox.y1+1,(name,b,fig.bbox)
    for ext in ['pdf','png','svg']:fig.savefig(F/(name+'.'+ext),dpi=450)
    plt.close(fig)
labels=['ASM','CASE'];layers=[au('11_'+s) for s in labels];nm=au('18_null').set_index('study');jack=au('12_jack_real').set_index('study');m=read('main').set_index('study');v=au('18_variants');films=read('CASE_results/films')
assert np.allclose(layers[1].groupby('cluster')[['ref','matched']].mean(),films[['D0','D1']]);assert len(layers[0])==24 and len(layers[1])==114
for s,q in zip(labels,layers):assert np.allclose([q.w@q.ref,q.w@q.matched],[m.loc[s].D0,m.loc[s].D1])
fig=canvas(145)
for k,(s,unit,lim) in enumerate(zip(labels,['archive units','µS'],[36,9])):
    ax=fig.add_axes([.108+.492*k,.525,.357,.381]);panel(ax,'AB'[k],['ASM  ·  24 pictures','CASE  ·  8 films'][k]);q=layers[k];x,y=(q.ref,q.matched) if not k else (films.D0,films.D1);assert max(x.max(),y.max())<lim
    ax.plot([0,lim],[0,lim],color=pale,ls=(0,(4,2)),lw=1,zorder=0,label='Equal distances');ax.scatter(x,y,s=20 if not k else 28,marker='o' if not k else 's',color=blue if not k else orange,edgecolor='white',lw=.5,alpha=.88);ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='All pairs ('+unit+')',ylabel='Matched pairs ('+unit+')');ticks=np.arange(0,lim+1,6 if not k else 1.5);ax.set_xticks(ticks);ax.set_yticks(ticks);ax.set_aspect('equal',adjustable='box');ax.legend(loc='upper left',labelcolor=muted)
ax=fig.add_axes([.263,.102,.441,.273]);ax.axvline(0,color=pale,lw=.9,ls='--');ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.set(xlim=(-13,13),ylim=(-.6,4),yticks=[3,2.2,.9,.1],yticklabels=['Crossed bootstrap','People only','Crossed bootstrap','People only'],xlabel='Reduction in mean distance, G (%)');ax.set_xticks([-12,-8,-4,0,4,8,12]);fig.text(.043,.391,'C   Relative reduction',weight='bold',fontsize=9.5);fig.text(.732,.391,'G  [95% interval]',weight='bold',fontsize=8.5)
for k,s in enumerate(labels):
    r=m.loc[s];color=[blue,orange][k];fig.text(.043,.102+.273*(3.6-2.1*k)/4.6,s,fontsize=8.5,weight='bold',va='center',color=color)
    for j,typ in enumerate(['joint','fixed']):
        lo,hi=r[typ+'_lo'],r[typ+'_hi'];y=3-2.1*k-.8*j;ax.errorbar(r.G,y,xerr=[[r.G-lo],[hi-r.G]],color=color,marker=['o','s'][k],mfc=color if not j else 'white',ms=4.6,capsize=2.6,lw=1.2,mew=1);ax.text(1.06,y,f'{r.G:.2f}  [{lo:.2f}, {hi:.2f}]'.replace('-','−'),transform=ax.get_yaxis_transform(),va='center',fontsize=8.4)
output(fig,'Fig1')
fig=canvas(150)
for k,s in enumerate(labels):
    q=layers[k];x=q.share*100;y=q.ref;ax=fig.add_axes([.105+k*.493,.603,.362,.311]);panel(ax,'AB'[k],['ASM  ·  Picture','CASE  ·  10-s window'][k]);
    if not k:mask=np.arange(24)<12;groups=['Threat','Neutral']
    else:
        win=read('CASE_results/windows');assert np.array_equal(win.film,q.cluster);mask=win.window<=win.groupby('film').window.transform('median');groups=['First half','Second half']
    for l,sel in enumerate([mask,~mask]):ax.scatter(x[sel],y[sel],s=22 if not k else 14,marker=['o','^'][l],color=[blue,orange][l],lw=.32,edgecolor='white',alpha=.84,label=groups[l]);
    ax.set(xlim=(0,max(x)*1.12),ylim=(0,max(y)*1.12),xlabel='Pairs meeting the rating criterion (%)',ylabel='All-pair distance ('+['archive units','µS'][k]+')');ax.xaxis.set_major_locator(MaxNLocator(5));ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.24),columnspacing=1.1,handletextpad=.15)
    ax=fig.add_axes([.105+k*.493,.137,.362,.285]);panel(ax,'CD'[k],s+'  ·  Permutation distributions');t=au('18_'+s+'_perm');assert len(t)==5000;edges=np.arange(-12,26,.75);assert t.fixed.min()>edges.min() and t.pooled.max()<edges.max()
    for col,c,ls in [('fixed',blue,'-'),('pooled',orange,'--')]:
        val=t[col].iloc[0];hist,_=np.histogram(t[col].iloc[1:],bins=edges,density=True);ax.stairs(hist,edges,color=c,fill=True,alpha=.12);ax.stairs(hist,edges,color=c,lw=1.1,linestyle=ls);ax.axvline(val,c=c,ls=ls,lw=1.35)
    ax.set(xlim=(-12,25),xticks=[-10,-5,0,5,10,15,20,25],xlabel='Reduction in mean distance, G (%)',ylabel='Probability density');ax.yaxis.set_major_locator(MaxNLocator(4))
fig.legend(handles=[Line2D([],[],color=blue,label='Fixed composition'),Line2D([],[],color=orange,ls='--',label='Selection changes composition')],loc='lower center',bbox_to_anchor=(.5,.005),ncol=2)
output(fig,'Fig2')
fig=canvas(135)
for k,s in enumerate(labels):
    ax=fig.add_axes([.296,.593-.46*k,.637,.316]);panel(ax,'AB'[k],s);sel=[[('all_raw',0,'Raw amplitude'),('all_first',0,'First presentation'),('all_second',0,'Second presentation'),('clear_raw',0,'190 participants'),('all_log',0,'Log amplitude'),('all_rank',0,'Amplitude rank'),('all_positive',0,'Zero vs. positive'),('clear_positive',0,'Zero vs. positive, n = 190')],[('main',.25,'Main threshold, 0.25'),('main',.1,'Threshold, 0.10'),('main',.5,'Threshold, 0.50'),('no_both5',.25,'Exclude both at 5'),('lag2',.25,'2-s lag'),('flag_mask',.25,'Flagged records masked'),('rise',.25,'Short-term rise'),('no_baseline',.25,'No baseline subtraction')]][k]
    ax.axvline(0,c=pale,ls='--',lw=.9);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    for h,(variant,tol,title) in enumerate(sel):
        r=v[(v.study==s)&(v.variant==variant)&(v.tol==tol)].iloc[0];a,b=r.fixed,r.pooled;assert min(a,b)>-4 and max(a,b)<18;ax.plot([a,b],[h,h],lw=1,color=pale);ax.plot(a,h,'o',c=blue,ms=4.8);ax.plot(b,h,'^',c=orange,ms=5.1)
    ax.set(xlim=(-4,18),ylim=(7.55,-.55),yticks=np.arange(8),yticklabels=[x[2] for x in sel],xticks=np.arange(-4,18,4));
    if k:ax.set_xlabel('Reduction in mean distance, G (%)')
fig.legend(handles=[Line2D([],[],color=c,marker=mk,ls='none',label=t,ms=5) for c,mk,t in [(blue,'o','Fixed composition'),(orange,'^','Selection changes composition')]],ncol=2,loc='lower center',bbox_to_anchor=(.5,.005),handletextpad=.2)
output(fig,'FigS1')
fig=canvas(89);sim=read('ASM_results/sensitivity_sim');aa=fig.add_axes([.102,.225,.38,.62]);ab=fig.add_axes([.601,.225,.36,.62]);panel(aa,'A','Sensitivity to latent association');panel(ab,'B','Latent correlation = 0.50')
for l,(key,label,c,marker,ls) in enumerate([('continuous','Continuous',ink,'o','-'),('gain','Gain',blue,'s','--'),('zero60','60% zeros',steel,'^',':'),('both','Gain + zeros',orange,'D','-.')]):
    z=sim[sim.scenario==key];aa.plot(z.latent_rho,z.mean_G,marker=marker,c=c,ls=ls,lw=1.1,ms=4,label=label);t=z[z.latent_rho==.5].iloc[0];ab.errorbar(l,t.mean_G,yerr=[[t.mean_G-t.q025],[t.q975-t.mean_G]],marker=marker,c=c,capsize=3,lw=1,ms=5);ab.text(l,t.q975+.65,f'{t.mean_G:.2f}',ha='center',fontsize=8,color=c)
aa.set(xlabel='Latent correlation',ylabel='Mean G (%)',ylim=(-3,90),xticks=[0,.2,.5,.8,1]);ab.set(xlim=(-.55,3.55),ylim=(0,18),ylabel='Simulated G (%)',xticks=range(4),xticklabels=['Cont.','Gain','Zeros','Both']);fig.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,.015),columnspacing=1.25);output(fig,'FigS2')
fig=canvas(142);q=read('CASE_results/windows');assert np.allclose(q.D0,layers[1].ref) and np.allclose(q.matched/q.valid_pairs,layers[1].share)
for k,(film,t) in enumerate(q.groupby('film')):
    row,col=divmod(k,2);ax=fig.add_axes([.098+.49*col,.784-.218*row,.375,.142]);panel(ax,chr(65+k),f'Film {film}');ax.plot(t.window*10,t.D0,'o-',c=blue,ms=3,lw=1.15);ax.plot(t.window*10,t.D1,'^--',c=orange,ms=3.4,lw=1);ax.set(xlim=(0,q.window.max()*10+6),ylim=(0,np.ceil(q[['D0','D1']].max().max())),yticks=[0,4,8,12]);ax.xaxis.set_major_locator(MaxNLocator(6,integer=True));ax.tick_params(labelbottom=row==3)
fig.text(.018,.53,'Mean absolute difference in GSR change (µS)',rotation=90,ha='center',va='center');fig.text(.52,.066,'Window start relative to film onset (s)',ha='center');fig.legend(fig.axes[0].lines,['All pairs','Matched pairs'],ncol=2,loc='lower center',bbox_to_anchor=(.5,.001));output(fig,'FigS3')
