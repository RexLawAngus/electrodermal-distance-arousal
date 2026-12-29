"""Empirical robustness. q always conditional on eligible pairs in the stratum."""
from audit11 import designs,weights,out,np,pd,load
from case_validate import windows

def calc(name,label,R,Y,f,tol,ex=False):
    n=R.shape[1];i,j=np.triu_indices(n,1);d=abs(Y[:,:,i]-Y[:,:,j]).mean(0);ok=np.isfinite(d)
    if ex:ok&=~((R[:,i]==5)&(R[:,j]==5))
    hit=ok&(abs(R[:,i]-R[:,j])<=tol+1e-10);use=(hit.sum(1)>=10)&(np.isfinite(Y[0]).sum(1)>=20) if name=='CASE' else np.ones(len(f),bool)
    d=np.nan_to_num(d[use]);ok=ok[use];hit=hit[use];f=f[use];w=weights(f);groups=f if name=='CASE' else f//12
    a=ok.sum(1);c=hit.sum(1);assert c.min()>0 and (name=='ASM' or (len(f)>=80 and len(set(f))>=6))
    b=(d*ok).sum(1)/a;m=(d*hit).sum(1)/c;q=c/a;v=w*q/(w@q);base=w@b
    fixed=100*(1-w@m/base);pool=100*(1-v@m/base);mix=100*((w-v)@b)/base;within=100*(v@(b-m))/base
    between=0
    for group in np.unique(groups):
        k=groups==group;between+=100*(w[k].sum()-v[k].sum())*np.average(b[k],weights=w[k])/base
    assert np.isclose(pool,mix+within) and np.isclose(mix,100*(1-(w@(q*b))/(w@q)/base))
    flat=100*(1-np.average(m,weights=c)/np.average(b,weights=a));flatmix=100*(1-np.average(b,weights=c)/np.average(b,weights=a))
    return dict(study=name,variant=label,tol=tol,n=n,layers=len(f),eligible=a.sum(),hits=c.sum(),ref=base,matched=w@m,fixed=fixed,pooled=pool,mix=mix,between=between,inside=mix-between,within=within,contrast=pool-fixed,flat=flat,flat_mix=flatmix)

def case_features(R,Y,f):
    feat=np.load('CASE_results/features.npz');level=feat['level'];a=Y[0];x=pd.read_csv(out/'13_segments.csv');pan=x[x.segment>0].sort_values(['film','segment','person']);base=x[x.segment==-1].sort_values(['film','person'])
    def bad(q):return ((q.neg+q.zero+q.jump>0)|(q.flat>=1000)).to_numpy()
    mask=bad(pan).reshape(a.shape)|bad(base).reshape(8,30)[f-1];assert mask.sum()==281 and np.allclose(pan.med.to_numpy().reshape(a.shape),level)
    early=a.copy();late=a.copy();rise=a.copy()
    for k in range(30):
        df=pd.read_csv(f'CASE/annotations/sub_{k+1}.csv');starts=df.groupby('video').jstime.min()
        with np.load(f'CASE/eda/{k+1}.npz') as p:t,g,v=p['t'],p['g'],p['v']
        def seg(ts,length,code):
            l,h=t.searchsorted([ts,ts+length]);return g[l:h][v[l:h]==code]
        for film in np.unique(f):
            start=starts[film];idx=f==film;pre=seg(start-30000,30000,11);e,l=[np.median(z[z>0]) for z in np.array_split(pre,2)];early[idx,k]=level[idx,k]-e;late[idx,k]=level[idx,k]-l
            for row in np.flatnonzero(idx):
                vals=seg(start+10000*windows.index[row][1],10000,film);bins=np.array([np.median(z[z>0]) for z in np.array_split(vals,100)]);rise[row,k]=np.maximum(0,bins[10:]-bins[:-10]).mean()
    assert np.isfinite(rise).all();return {'main':a,'no_both5':a,'lag2':feat['lag'],'no_baseline':level,'early':early,'late':late,'flag_mask':np.where(mask,np.nan,a),'rise':rise}

def run():
    rows=[]
    for name,R,Y,f,tol in designs():
        if name=='ASM':
            data=load();clear=data.groupby('Subject').clear.first().to_numpy();assert clear.sum()==190 and (np.sort(data.Stimulus.unique())[:12]==sorted(x for x in data.Stimulus.unique() if '_Att_' in x)).all()
            for sample,ids in [('all',np.ones(len(clear),bool)),('clear',clear)]:
                y=Y[:,:,ids];u=R[:,ids];rank=np.stack([pd.DataFrame(t).rank(axis=1).values for t in y])
                for label,x in [('raw',y),('first',y[:1]),('second',y[1:]),('positive',(y>0).astype(float)),('log',np.log1p(y)),('rank',rank)]:
                    for threshold in [0,1,2]:rows.append(calc(name,sample+'_'+label,u,x,f,threshold))
                for label,sel in [('Att',f<12),('Neu',f>=12)]:rows.append(calc(name,sample+'_'+label,u[sel],y[:,sel],f[sel],0))
        else:
            for label,x in case_features(R,Y,f).items():
                for threshold in [.1,.25,.5]:rows.append(calc(name,label,R,x[None],f,threshold,label=='no_both5'))
    z=pd.DataFrame(rows);a=z[z.study=='CASE'].set_index(['variant','tol']);orig=pd.read_csv('CASE_results/estimates.csv')
    for t in orig.itertuples():
        r=a.loc[{'tight':('main',.1),'wide':('main',.5)}.get(t.variant,(t.variant,.25))];assert np.allclose([r.fixed,r.eligible,r.hits],[t.G,t.pairs,t.matched])
    for t in pd.read_csv(out/'13_case.csv').itertuples():
        if t.variant not in ['reconstructed','signed']:assert np.isclose(a.loc[(t.variant,.25),'fixed'],t.G)
    chk=pd.read_csv('ASM_results/estimates.csv');b=z[z.study=='ASM'].set_index(['variant','tol'])
    for t in chk.query('category=="both"').itertuples():
        label={'1':'first','2':'second','average_distance':'raw'}[str(t.presentation)] if t.metric=='stored' else {'positive':'positive','log1p':'log'}[t.metric]
        if t.metric=='stored' or t.presentation=='average_distance':assert np.isclose(b.loc[(t.sample+'_'+label,0),'fixed'],t.gain_pct)
    z.to_csv(out/'18_variants.csv',index=False);print(z[['study','variant','tol','layers','fixed','pooled','mix','within','flat']].round(3).to_string(index=False))
if __name__=='__main__':run()
