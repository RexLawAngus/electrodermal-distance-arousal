from audit11 import *
from asm_check import frame
from asm_validation import gains
from asm_distance import dist,bootweights
from math import factorial,prod

def check(name,R,Y,f,tol):
    n=R.shape[1];rng=np.random.default_rng(121223);w=weights(f);i,j=np.triu_indices(n,1)
    if name=='ASM':
        d=frame('asm_scr_proofed').query('project=="3Z02"').dropna(subset=['amplitudes']);ids=sorted(load().Subject.unique());seq=d.sort_values('StimulusNumber').groupby('Subject').Stimulus.agg(tuple).loc[ids];blocks=pd.factorize(seq)[0]
        h,_=bootweights(n,np.random.default_rng(20261223));calc=lambda u:np.mean([dist(x,r0,h) for a in Y for x,r0 in zip(a,u)],0)
        v=100*(1-calc(R)/calc(np.zeros_like(R)));print('fixed',v[0],np.quantile(v[1:],[.025,.975]));pd.DataFrame({'G':v[1:]}).to_csv(out/'12_fixed.csv',index=False)
    else:
        seq=[tuple(pd.read_csv(f'CASE/annotations/sub_{k}.csv').query('1<=video<=8').video.unique()) for k in range(1,31)];assert len(set(seq))==30 and all(len(x)==8 for x in seq);blocks=np.array([x[0] for x in seq]);d=abs(Y[0,:,i]-Y[0,:,j]);base=d.mean(0)@w
    groups=[np.flatnonzero(blocks==k) for k in np.unique(blocks)];print(name,[len(g) for g in groups]);vals=[]
    for _ in range(100):
        p=np.tile(np.arange(n),(50,1))
        for g in groups:p[:,g]=rng.permuted(p[:,g],axis=1)
        if not vals:p[0]=np.arange(n)
        u=R[:,p].transpose(1,0,2)
        if not tol:vals.extend(gains(u,Y[None]))
        else:
            hit=abs(u[:,:,i]-u[:,:,j])<=tol+1e-10;vals.extend(100*(1-((hit*d.T).sum(-1)/hit.sum(-1))@w/base))
    a=np.array(vals);assert np.isclose(a[0],-.223211190245 if not tol else 1.6193996063);print(a[0],a[1:].mean(),np.quantile(a[1:],[.025,.975]),(abs(a)>=abs(a[0])-1e-10).mean());return a
if __name__=='__main__':pd.DataFrame({args[0]:check(*args) for args in designs()}).to_csv(out/'12_order.csv',index=False)
