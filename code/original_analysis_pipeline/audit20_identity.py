"""Check total covariance and alternative reference decompositions against 11/18."""
from pathlib import Path
import pandas as pd,numpy as np
p=Path('audit_results');out=[]
for name in ('ASM','CASE'):
    x=pd.read_csv(p/f'11_{name}.csv');w=x.w.to_numpy();q=x.share.to_numpy();b=x.ref.to_numpy();m=x.matched.to_numpy();Q=w@q;B=w@b;v=w*q/Q
    cov=(w*q)@m-Q*B;between=w@((q-Q)*(b-B));within=w@(q*(m-b));assert np.isclose(cov,between+within)
    scale=-100/(Q*B);pool=scale*cov;c=scale*between;l=scale*within;fixed=100*(1-w@m/B);alt=100*((w-v)@m)/B
    assert np.isclose(fixed+alt,pool) and np.isclose(pool,c+l)
    prev=pd.read_csv(p/'18_null.csv').set_index('study').loc[name];assert np.allclose([pool,c,l,fixed],prev[['pooled','mix','within','fixed']].to_numpy(float))
    out.append([name,Q,B,pool,c,l,fixed,alt,(c+alt)/2]);print(out[-1])
pd.DataFrame(out,columns='study Q B pooled mix_ref within_v fixed mix_matched mix_symmetric'.split()).to_csv('lit20/20_identity.csv',index=False)
