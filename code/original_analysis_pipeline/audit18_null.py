"""Post hoc fixed-material matching composition. Compare to stored permutation series."""
from audit12_jack import endpoint,designs,np,pd,out,weights

def run(name,R,Y,f,tol):
    n=R.shape[1];i,j=np.triu_indices(n,1);w=weights(f);d=abs(Y[:,:,i]-Y[:,:,j]).mean(0);b=d.mean(1);base=w@b
    count=(abs(R[:,i]-R[:,j])<=tol+1e-10).sum(1);v=w*count/(w@count);mix=100*(1-v@b/base)
    rng=np.random.default_rng(20261227 if tol else 20261223);p=np.vstack([np.arange(n)]+[rng.permutation(n) for _ in range(4999)])
    pieces=[]
    for part in np.array_split(p,125):
        u=R[:,part].transpose(1,0,2)
        if tol:
            h=abs(u[:,:,i]-u[:,:,j])<=tol+1e-10;assert (h.sum(2)==count).all();m=np.einsum('bki,ki->bk',h,d)/count
        else:
            g=u.reshape(-1,n);s=0
            for x in Y:
                xx=np.broadcast_to(x,u.shape).reshape(-1,n);s=s+endpoint(xx,g).sum(1).reshape(len(part),-1)
            m=s/(2*len(Y)*count)
        pieces.append(m)
    m=np.vstack(pieces);old=100*(1-m@w/base);pooled=100*(1-m@v/base);delta=pooled-mix
    assert np.allclose(old[1:],pd.read_csv(name+'_results/permutation.csv').G_pct,atol=1e-9)
    for k in (0,1,100,4999):
        u=R[:,p[k]];h=abs(u[:,i]-u[:,j])<=tol+1e-10;assert np.allclose(m[k],(d*h).sum(1)/count)
    pd.DataFrame(dict(fixed=old,pooled=pooled,within=delta)).to_csv(out/f'18_{name}_perm.csv',index=False)
    z=pooled[1:];return [name,old[0],pooled[0],mix,delta[0],z.mean(),z.std(ddof=1)/np.sqrt(len(z)),*np.quantile(z,[.025,.975]),(z>=10).mean(),(abs(delta)>=abs(delta[0])-1e-10).mean(),(abs(old[1:])>=10).mean()]
if __name__=='__main__':
    q=pd.DataFrame([run(*a) for a in designs()],columns='study fixed pooled mix within null_mean mean_mcse q025 q975 freq_ge10 centered_p fixed_abs_ge10'.split());q.to_csv(out/'18_null.csv',index=False);print(q.to_string(index=False))
