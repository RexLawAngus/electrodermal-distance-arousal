from audit11 import designs,weights,out,np,pd
from asm_check import frame
from asm_distance import load

def center(d):
    n=len(d);s=d.sum(1);e=d-(s[:,None]+s)/(n-2)+s.sum()/((n-1)*(n-2));np.fill_diagonal(e,0);assert np.max(abs(e.sum(1)))<1e-7;return e

def blocks(name):
    if name=='ASM':
        d=frame('asm_scr_proofed').query('project=="3Z02"').dropna(subset=['amplitudes']);ids=sorted(load().Subject.unique());return pd.factorize(d.sort_values('StimulusNumber').groupby('Subject').Stimulus.agg(tuple).loc[ids])[0]
    return np.array([pd.read_csv(f'CASE/annotations/sub_{i}.csv').query('1<=video<=8').video.iloc[0] for i in range(1,31)])

def compute(name,R,Y,f,tol):
    n=R.shape[1];w=weights(f);i,j=np.triu_indices(n,1);groups=blocks(name);rng=np.random.default_rng(161226);m=5000
    def mat(x):return center(abs(x[:,None]-x))
    A=np.stack([mat(x) for x in R]);B=np.stack([[mat(x) for x in y] for y in Y]);b=B.mean(0)
    def inner(a,c):return np.einsum('kij,kij,k->',a,c,w)/(n*(n-3))
    yy=np.mean([inner(y,y) for y in B]);norm=np.sqrt(inner(A,A)*yy);obs=inner(A,b)/norm
    if name=='ASM':
        C=np.stack([center((x[:,None]!=x).astype(float)) for x in R]);print('ASM categorical',inner(C,b)/np.sqrt(inner(C,C)*yy),flush=True)
    # Gather contiguous vectors for each edge; use symmetry to halve work.
    a=np.ascontiguousarray(A.transpose(1,2,0).reshape(n*n,-1));z=np.ascontiguousarray((b[:,i,j].T*w)*2/(n*(n-3)*norm));rows=[]
    for restrict in [False,True]:
        p=np.tile(np.arange(n),(m,1));labels=groups if restrict else np.zeros(n)
        for label in np.unique(labels):
            ids=np.flatnonzero(labels==label);p[1:,ids]=rng.permuted(p[1:,ids],axis=1)
        vals=[];buf=np.empty_like(z)
        for idx in p:
            np.take(a,idx[i]*n+idx[j],axis=0,out=buf,mode='clip');vals.append(np.einsum('ij,ij->',buf,z))
        vals=np.array(vals);assert np.isclose(obs,vals[0]);assert np.isclose(vals[1],inner(A[:,p[1]][:,:,p[1]],b)/norm)
        pv=(vals>=vals[0]-1e-13).mean();row=[name,restrict,obs,vals[1:].mean(),*np.quantile(vals[1:],[.025,.975]),pv];print(row,flush=True);rows.append(row);np.savetxt(out/f'16_{name}_{int(restrict)}.csv',vals,header='stat',comments='')
    return rows
if __name__=='__main__':
    q=pd.DataFrame([row for args in designs() for row in compute(*args)],columns='study restricted statistic null_mean q025 q975 p'.split());ix=q[~q.restricted].sort_values('p').index;q.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(q.loc[ix,'p'].values*[2,1]));q.to_csv(out/'16_test.csv',index=False)
