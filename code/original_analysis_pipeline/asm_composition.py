"""Post-plan diagnostic: exact U-centering decomposition, not a causal attribution."""
import numpy as np,pandas as pd
from asm_validation import load,gains,OUT

def components(y):
    n=y.shape[-1];m=np.zeros(y.shape[1:]);
    for p in y:
        for k,x in enumerate(p):
            d=abs(x[:,None]-x);m[k]+=d.sum(1)/((n-1)*len(y))
    base=m.mean(-1);a=(m-base[:,None])*(n-1)/(n-2)
    assert np.allclose(a.sum(1),0) and np.allclose((m-base[:,None])*(n-1)-(n-2)*a,0)
    return base,a

def summarize(y,rr,base,a):
    n=rr.shape[-1];count=np.stack([(rr==v).sum(-1) for v in range(1,10)],-1)
    degree=np.take_along_axis(count,rr-1,-1)-1
    comp=-200*(degree*a).sum(-1)/degree.sum(-1);rows=[]
    for key,sl in [('all',slice(None)),('Att',slice(0,12)),('Neu',slice(12,None))]:
        g=gains(rr[:,sl],y[None,:,sl]);c=comp[:,sl].mean(-1)/base[sl].mean();rows.append(np.column_stack((g,c,g-c)))
    return np.stack(rows,axis=1)

def main():
    d=load();mat=lambda col:d.pivot(index='Stimulus',columns='Subject',values=col).to_numpy();y=np.stack([mat(1),mat(2)]);r=mat('R');base,a=components(y);obs=summarize(y,r[None],base,a)[0]
    # Independent check of decomposition via pair enumeration and residual row sums.
    i,j=np.triu_indices(r.shape[1],1);same=r[:,i]==r[:,j];v=abs(y[:,:,i]-y[:,:,j]).mean(0);e=v-base[:,None]-a[:,i]-a[:,j]
    for x in e:assert np.max(abs(np.bincount(i,weights=x,minlength=r.shape[1])+np.bincount(j,weights=x)))<1e-7
    assert np.isclose(-100*((same*e).sum(1)/same.sum(1)).mean()/base.mean(),obs[0,2])
    rng=np.random.default_rng(20261223);sim=[]
    for start in range(0,4999,40):
        idx=np.stack([rng.permutation(346) for _ in range(min(40,4999-start))]);sim.append(summarize(y,r[:,idx].transpose(1,0,2),base,a))
    null=np.concatenate(sim);assert np.allclose(null[:,0,0],pd.read_csv(OUT/'permutation.csv').G_pct)
    rows=[]
    for j,group in enumerate(['all','Att','Neu']):
        for k,key in enumerate(['G','composition','residual']):
            x=null[:,j,k];val=obs[j,k];rows.append([group,key,val,*np.quantile(x,[.025,.975]),(1+(abs(x)>=abs(val)).sum())/5000])
    q=pd.DataFrame(rows,columns=['group','term','points','null025','null975','p_unadjusted']);print(q.round(5).to_string(index=False));q.to_csv(OUT/'composition.csv',index=False)
if __name__=='__main__':main()
