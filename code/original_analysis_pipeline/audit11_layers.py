"""Paired diagnostics: which strata do matched pairs overrepresent? No new primary tests."""
from audit12_jack import *

def contrast(R,Y,f,tol):
    n=R.shape[1];w=weights(f);i,j=np.triu_indices(n,1);d=abs(Y[:,:,i]-Y[:,:,j]).mean(0);h=abs(R[:,i]-R[:,j])<=tol+1e-10
    def loo(mat):
        full=mat.sum(1);loss=np.array([np.bincount(i,x,n)+np.bincount(j,x,n) for x in mat]);return np.c_[full,full[:,None]-loss]
    b=loo(d)/loo(np.ones_like(d));tot=loo(h);m=loo(d*h)/tot;v=w[:,None]*tot/(w@tot);ref=w@b
    within=(v*(b-m)).sum(0)/ref*100;mix=((w[:,None]-v)*b).sum(0)/ref*100;old=100*(1-(w@m)/ref);pool=100*(1-(v*m).sum(0)/ref);assert np.allclose(pool,within+mix)
    group=f if tol else np.repeat([0,1],12);between=np.zeros_like(ref)
    for k in np.unique(group):
        sel=group==k;between+=(w[sel].sum()-v[sel].sum(0))*np.average(b[sel],axis=0,weights=w[sel])*100/ref
    return dict(original=old,pooled=pool,mix=mix,between_groups=between,inside_groups=mix-between,within=within,contrast=pool-old),v[:,0],b[:,0],m[:,0]

def main():
    rows=[];st=[];leave=[]
    for name,R,Y,f,tol in designs():
        z,v,b,m=contrast(R,Y,f,tol);w=weights(f);groups=f if tol else np.repeat(['Att','Neu'],12)
        for k in np.unique(groups):
            a=groups==k;st.append([name,k,w[a].sum(),v[a].sum(),np.average(b[a],weights=w[a]),np.average(m[a],weights=w[a])])
        for k in np.unique(f):
            sel=f!=k;ww=w*sel
            if not tol:
                for group in np.unique(groups):ww[groups==group]*=.5/ww[groups==group].sum()
            ww/=ww.sum();vv=v*ww/w;vv/=vv.sum();ref=ww@b;leave.append([name,k,100*(1-ww@m/ref),100*(1-vv@m/ref),100*((ww-vv)@b)/ref])
        for key,x in z.items():
            se=np.sqrt(len(x)-2)*x[1:].std();c=2.045 if tol else 1.967;rows.append([name,key,x[0],x[1:].min(),x[1:].max(),x[0]-c*se,x[0]+c*se])
        assert np.allclose([z['original'][1:].min(),z['original'][1:].max()],pd.read_csv(out/'12_jack_real.csv').set_index('study').loc[name,['min','max']].to_numpy(float))
    for fn,data,fields in [('leave_stimulus',leave,'study index original pooled mix'),('layers',st,'study stratum w v ref matched'),('layer_jack',rows,'study term value min max lo hi')]:
        q=pd.DataFrame(data,columns=fields.split());print(q.round(4).to_string(index=False));q.to_csv(out/f'11_{fn}.csv',index=False)
if __name__=='__main__':main()
