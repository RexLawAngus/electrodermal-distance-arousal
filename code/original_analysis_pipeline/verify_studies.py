"""Independent brute-force cross-checks of both estimators; rerun after main scripts."""
import numpy as np,pandas as pd,sys
from itertools import combinations
from case_validate import r,windows,vid,OUT,estimate
from asm_validation import gains

def brute(a,scores,tol=.25,nofive=False,chosen=None):
    by={}; counts=[]
    for row,(x,u,v) in enumerate(zip(a,scores,vid)):
        idx=np.where(np.isfinite(x))[0];z=[(abs(x[l]-x[h]),abs(u[l]-u[h])<=tol+1e-10) for l,h in combinations(idx,2) if not(nofive and u[l]==5 and u[h]==5)]
        hit=[val for val,ok in z if ok]
        if chosen is not None:
            if row not in chosen:continue
        elif len(idx)<20 or len(hit)<10:continue
        assert len(hit);counts.append(row);by.setdefault(v,[]).append([np.mean([val for val,_ in z]),np.mean(hit)])
    d0,d1=np.mean([np.mean(p,axis=0) for p in by.values()],axis=0);return np.array([d0,d1,100*(1-d1/d0)]),counts

def test():
    rng=np.random.default_rng(124);rr=rng.integers(1,10,(25,7,40));x=rng.integers(0,8,(25,2,7,40));result=gains(rr,x)
    i,j=np.triu_indices(40,1)
    for a,b,c in zip(rr,x,result):
        q=abs(b[:,:,i]-b[:,:,j]);mask=a[:,i]==a[:,j];assert np.isclose(c,100*(1-((q*mask).sum(2)/mask.sum(1)).mean()/q.mean()))
    assert abs(gains(rr,rr[:,None])-100).max()<1e-9
    tmp=rng.normal(size=r.shape);tmp[:5,:4]=np.nan;tmp[6,:15]=np.nan
    for name,tol,nofive in [('main_test',.25,False),('no5',.25,True),('tight',.1,False)]:
        ref,idx=brute(tmp,r,tol,nofive);fast=estimate(name,tmp,tol,nofive);assert len(idx)==fast['nwin'] and np.allclose(ref,[fast['D0'],fast['D1'],fast['G']])
    print('Synthetic and missing-value checks passed.')

def observed():
    est=pd.read_csv(OUT/'estimates.csv').set_index('variant');data=np.load(OUT/'features.npz');a=data['change']
    for name,field,tol in [('main','change',.25),('tight','change',.1),('wide','change',.5),('no_both5','change',.25),('lag2','lag',.25),('no_baseline','level',.25)]:
        ref,idx=brute(data[field],r,tol,name=='no_both5');assert np.allclose(est.loc[name,['D0','D1','G']].astype(float),ref)
        if name=='main':chosen=idx
    rng=np.random.default_rng(20261227);null=pd.read_csv(OUT/'permutation.csv').G_pct.values
    for k in range(5):
        ref,_=brute(a,r[:,rng.permutation(30)],chosen=chosen);assert np.isclose(ref[2],null[k])
    print('Observed CASE and first five permuted estimates passed.')
    for folder,g in [('CASE_results',est.loc['main','G']),('ASM_results',pd.read_csv('ASM_results/estimates.csv').iloc[6].gain_pct)]:
        x=pd.read_csv(folder+'/permutation.csv').G_pct.dropna();print(folder,g,len(x),(1+(np.abs(x)>=abs(g)).sum())/(len(x)+1))
if __name__=='__main__':
    test()
    if '--real' in sys.argv:observed()
