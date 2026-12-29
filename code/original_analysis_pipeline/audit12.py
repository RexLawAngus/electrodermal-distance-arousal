"""Design-based stress tests; exact finite product population, fixed stimulus target."""
from audit11 import *
from asm_distance import dist
from asm_validation import gains
B=299; K=199; N=300

def inject(y,r,beta,asm):
    return y*np.exp(beta*(r-5)) if asm else y+beta*(r-5)

def truth(R,Y,w,tol,beta):
    # independent empirical donors, including coincident donors for two new people
    ans=[]
    for u,x in zip(R,Y.transpose(1,0,2)):
        scores,c=np.unique(u,return_counts=True);p=c/len(u);hit=abs(scores[:,None]-scores)<=tol+1e-10
        d=np.zeros(hit.shape)
        for y in x:
            a=inject(y,scores[:,None],beta,tol==0)
            for j,v in enumerate(a):
                v=np.sort(v);cs=np.r_[0,v.cumsum()];k=v.searchsorted(a)
                d[j]+=((2*k-len(v))*a+cs[-1]-2*cs[k]).mean(1)/len(v)/len(x)
        assert np.allclose(d,d.T);mass=np.outer(p,p);ans.append([(mass*d).sum(),(mass*d)[hit].sum()/mass[hit].sum()])
    ref,same=w@np.array(ans);return 100*(1-same/ref)

def run(name,R,Y,f,tol,beta):
    asm=name=='ASM';rng=np.random.default_rng(23122026+asm);n=R.shape[1];w=weights(f);target=truth(R,Y,w,tol,beta);rows=[]
    if beta==0:assert abs(target)<1e-10;target=0.
    i,j=np.triu_indices(n,1);idx=np.unique(f,return_inverse=True)[1]
    for rep in range(N):
        u=R[:,rng.integers(n,size=n)];y=inject(Y[:,:,rng.integers(n,size=n)],u,beta,asm)
        h=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,B)])
        tw=np.column_stack([rng.multinomial(m,np.ones(m)/m,B) for m in ([12,12] if asm else [8])])[:,idx]*w
        perm=np.stack([rng.permutation(n) for _ in range(K)])
        if asm:
            def calc(g):return np.mean([np.stack([dist(x,r0,h) for x,r0 in zip(xx,g)],1) for xx in y],0)
            ref=calc(np.zeros_like(u));same=calc(u);null=gains(u[:,perm].transpose(1,0,2),y[None]);empty=0
            assert np.isclose(gains(u[None],y[None])[0],100*(1-same[0].mean()/ref[0].mean()))
        else:
            d=abs(y[0,:,i]-y[0,:,j]);hit=abs(u[:,i]-u[:,j]).T<=tol+1e-10;pw=h[:,i]*h[:,j];den=pw@hit.astype(float);empty=(den==0).sum()
            ref=(pw@d)/pw.sum(1)[:,None];same=(pw@(d*hit))/np.maximum(den,1);assert den[0].min()>0
            # Permute Y instead of R; use inverse-equivalent random permutations.
            z=y[0].T;null=[];coef=hit*(w/hit.sum(0));base=ref[0]@w
            for part in np.array_split(perm,10):
                a=z[part];null.extend(100*(1-np.einsum('bik,ik->b',abs(a[:,i]-a[:,j]),coef)/base))
            null=np.array(null)
        fixed=np.broadcast_to(w,ref.shape).copy();joint=np.vstack([w,tw]);
        if empty:
            for t0 in [fixed,joint]:
                for k in np.unique(f):
                    sel=f==k;tmp=t0[:,sel]*(den[:,sel]>0);cnt=tmp.sum(1);old=t0[:,sel].sum(1);assert ((cnt>0)|(old==0)).all();t0[:,sel]=tmp*(old/np.where(cnt,cnt,1))[:,None]
        def stat(t):return 100*(1-(same*t).sum(1)/(ref*t).sum(1))
        a,b=stat(fixed),stat(joint);p=(1+(abs(null)>=abs(a[0])-1e-12).sum())/(K+1)
        rows.append([name,beta,rep,target,a[0],p,empty,*np.quantile(a[1:],[.025,.975]),*np.quantile(b[1:],[.025,.975])])
    q=pd.DataFrame(rows,columns='study beta rep truth G p empty flo fhi jlo jhi'.split());print(name,beta,target,q.G.mean(),(q.p<=.05).mean(),flush=True);return q
if __name__=='__main__':
    allruns=[];summ=[]
    for args in designs():
        for b in ([0,.2] if args[0]=='ASM' else [0,1.5]):
            q=run(*args,b);allruns.append(q);rec=dict(study=args[0],beta=b,n=N,target=q.truth.iloc[0],mean=q.G.mean(),sd=q.G.std(),rejection=(q.p<=.05).mean(),empty=q['empty'].sum())
            for k in 'fj':
                lo=q[k+'lo'];hi=q[k+'hi'];rec[k+'coverage']=((lo<=q.truth)&(hi>=q.truth)).mean();rec[k+'width']=(hi-lo).mean()
            summ.append(rec);pd.concat(allruns).to_csv(out/'12_runs.csv',index=False);pd.DataFrame(summ).to_csv(out/'12_summary.csv',index=False)
