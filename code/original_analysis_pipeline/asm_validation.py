"""Run main ASM permutation and calibration simulations. No original data exported."""
import numpy as np,pandas as pd
from asm_distance import load,dist,OUT

def gains(r,y):
    # shape: runs x items x people, and runs x presentations x items x people
    n=r.shape[-1];k=r.shape[1]; index=np.arange(1,n+1);base=(2*index-n-1)
    total=0;near=0
    for x in y.transpose(1,0,2,3):
        # group by score then sort by amplitude; identify the rank within each equal-score block
        x=np.broadcast_to(x,r.shape);order=np.lexsort((x,r),axis=-1);s=np.take_along_axis(r,order,-1);v=np.take_along_axis(x,order,-1)
        change=np.diff(s,axis=-1)!=0;edge=np.ones(s.shape[:-1]+(1,),bool)
        left=np.maximum.accumulate(np.where(np.concatenate((edge,change),axis=-1),index,0),axis=-1)
        right=np.minimum.accumulate(np.where(np.concatenate((change,edge),axis=-1),index,n)[...,::-1],axis=-1)[...,::-1]
        den=(right-left).sum(-1)/2;assert (den>0).all()
        near=near+(((2*index-left-right)*v).sum(-1)/den).mean(-1)
        total=total+((np.sort(x,axis=-1)*base).sum(-1)/(n*(n-1)/2)).mean(-1)
    return 100*(1-near/total)

def permute():
    d=load();mat=lambda col:d.pivot(index='Stimulus',columns='Subject',values=col).to_numpy()
    r=mat('R');y=np.stack([mat(1),mat(2)])[None];seed=np.random.default_rng(20261223);actual=gains(r[None],y)[0]
    assert abs(actual+.2232111902451095)<1e-8
    vals=[]
    for i in range(0,4999,40):
        perm=np.stack([seed.permutation(346) for _ in range(min(4999-i,40))]);rr=r[:,perm].transpose(1,0,2);vals.extend(gains(rr,y))
    a=np.array(vals);p=(1+(abs(a)>=abs(actual)).sum())/(1+len(a));print('ASM',actual,a.mean(),np.quantile(a,[.025,.975]),p,flush=True)
    pd.DataFrame({'G_pct':a}).to_csv(OUT/'permutation.csv',index=False)

def sensitivity():
    # Artificial mechanism; rho refers to latent variables before discretization, gain and zeroing.
    rng=np.random.default_rng(20261224);out=[]
    for rho in [0,.2,.5,.8,1]:
        by={}
        for _ in range(10):
            shape=(20,24,346);z=rng.normal(size=shape);r=np.clip(np.rint(5+1.7*z),1,9).astype(int)
            latent=rho*z[:,None]+(1-rho**2)**.5*rng.normal(size=(20,2,24,346));amp=np.exp(.6*latent);gain=np.exp(.8*rng.normal(size=(20,1,1,346)));u=rng.random(size=amp.shape)
            for name,x in [('continuous',amp),('gain',amp*gain),('zero60',amp*(u>=.6)),('both',amp*gain*(u>=.6))]:
                by.setdefault(name,[]).extend(gains(r,x))
        for name,v in by.items():out.append([rho,name,len(v),np.mean(v),*np.quantile(v,[.025,.5,.975])])
    q=pd.DataFrame(out,columns='latent_rho scenario runs mean_G q025 median_G q975'.split());print(q.round(3).to_string(index=False),flush=True);q.to_csv(OUT/'sensitivity_sim.csv',index=False)

def coverage():
    # Independent rating and response profiles conditional on item; true G=0.
    rng=np.random.default_rng(20261225);n=80;k=8;b=399;rows=[]
    for rep in range(300):
        person=rng.normal(size=(1,n));item=rng.normal(size=(k,1));r=np.clip(np.rint(5+item+.7*person+1.5*rng.normal(size=(k,n))),1,9)
        amp=np.exp(.6*rng.normal(size=(1,n))+.3*item+.5*rng.normal(size=(k,n)))*(rng.random((k,n))>.6)
        w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,b)]); t=np.vstack([np.ones(k),rng.multinomial(k,np.ones(k)/k,b)])
        base=np.array([dist(x,np.zeros(n),w) for x in amp]).T;near=np.array([dist(x,g,w) for x,g in zip(amp,r)]).T
        val=100*(1-(near*t).sum(1)/(base*t).sum(1));assert np.isclose(val[0],gains(r[None],amp[None,None])[0]);lo,hi=np.quantile(val[1:],[.025,.975]);rows.append([val[0],lo,hi,int(lo<=0<=hi)])
    q=pd.DataFrame(rows,columns=['G','lo','hi','covered']);q.to_csv(OUT/'null_coverage.csv',index=False);print('coverage',q.mean())
if __name__=='__main__':permute();sensitivity();coverage()
