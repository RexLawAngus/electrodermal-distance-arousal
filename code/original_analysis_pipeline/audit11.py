"""Post-plan, fixed materials. Run in project root; no original outputs written."""
from pathlib import Path
import numpy as np, pandas as pd
from asm_distance import load
from case_validate import r,vid
out=Path('audit_results');out.mkdir(exist_ok=True)

def designs():
    data=load(); mat=lambda k:data.pivot(index='Stimulus',columns='Subject',values=k).to_numpy()
    yield 'ASM',mat('R'),np.stack([mat(1),mat(2)]),np.arange(24),0
    yield 'CASE',r,np.load('CASE_results/features.npz')['change'][None],vid,.25

def weights(f):
    _,idx,c=np.unique(f,return_inverse=True,return_counts=True);return 1/(len(c)*c[idx])

def audit(name,R,Y,f,tol):
    n=R.shape[1];w=weights(f);rows=[]
    for k,u in enumerate(R):
        d=np.abs(Y[:,k,:,None]-Y[:,k,None,:]).mean(0);m=d.sum(1)/(n-1);b=m.mean();a=(m-b)*(n-1)/(n-2)
        e=d-b-a[:,None]-a;np.fill_diagonal(e,0);assert np.allclose(e.sum(1),0)
        h=np.abs(u[:,None]-u)<=tol+1e-10;np.fill_diagonal(h,False);deg=h.sum(1);elig=deg>0
        s=d[h].mean();c=2*np.average(a,weights=deg);res=e[h].mean();assert np.isclose(s-b,c+res)
        rows.append([f[k],w[k],b,s,c,res,h.sum()/n/(n-1),elig.sum(),((d*h).sum(1)[elig]/deg[elig]).mean(),m[elig].mean(),d[~h&~np.eye(n,dtype=bool)].mean()])
    q=pd.DataFrame(rows,columns='cluster w ref matched endpoint residual share eligible anchor ref_anchor unmatched'.split());q.to_csv(out/f'11_{name}.csv',index=False)
    avg=lambda x:np.average(x,weights=w);g=lambda x,y:100*(1-x/y);b=avg(q.ref);s=avg(q.matched);p=w*q.share
    z=dict(study=name,D0=b,D1=s,G=g(s,b),composition=-100*avg(q.endpoint)/b,residual=-100*avg(q.residual)/b,anchor=g(avg(q.anchor),avg(q.ref_anchor)),eligible=q.eligible.sum(),vs_unmatched=g(s,avg(q.unmatched)),pooled=g(np.average(q.matched,weights=p),b),both_reweighted=g(np.average(q.matched,weights=p),np.average(q.ref,weights=p)))
    assert np.isclose(z['G'],{'ASM':-.2232111902451095,'CASE':1.619399606327343}[name]);return z
if __name__=='__main__':
    q=pd.DataFrame([audit(*args) for args in designs()]);print(q.T);q.to_csv(out/'11_summary.csv',index=False)
