"""Independent interval pilot: delete a whole person. Fixed stimulus set only."""
from audit12 import *

def endpoint(x,u=None):
    # Sum of distances from each person to others (optionally same-category).
    n=x.shape[-1];g=np.zeros_like(x) if u is None else u;order=np.lexsort((x,g));v=np.take_along_axis(x,order,1);s=np.take_along_axis(g,order,1)
    edge=np.ones((len(x),1),bool);chg=s[:,1:]!=s[:,:-1];idx=np.arange(n)
    l=np.maximum.accumulate(np.where(np.c_[edge,chg],idx,0),1);h=np.minimum.accumulate(np.where(np.c_[chg,edge],idx+1,n)[:,::-1],1)[:,::-1]
    cs=np.c_[np.zeros(len(x)),v.cumsum(1)];total=v*(2*idx-l-h)+np.take_along_axis(cs,h,1)+np.take_along_axis(cs,l,1)-2*cs[:,:-1]
    ans=np.empty_like(x);np.put_along_axis(ans,order,total,axis=1);return ans

def jack(u,y,tol,w):
    n=u.shape[1];a=sum(endpoint(x) for x in y)/len(y)
    if not tol:
        b=sum(endpoint(x,u) for x in y)/len(y);deg=np.take_along_axis(np.stack([(u==k).sum(1) for k in range(1,10)],1),u-1,1)-1
    else:
        h=abs(u[:,:,None]-u[:,None,:])<=tol+1e-10;deg=h.sum(2)-1;b=(abs(y[0,:,:,None]-y[0,:,None,:])*h).sum(2)
    def leave(z):return np.c_[z.sum(1),z.sum(1)[:,None]-2*z]
    denom=leave(deg);assert denom.min()>0;g=100*(1-(w@(leave(b)/denom))/(w@(leave(a)/leave(np.full_like(deg,n-1)))))
    se=g[1:].std(ddof=0)*np.sqrt(n-1);half=se*(1.967 if n==346 else 2.045)
    return g[0],se,g[0]-half,g[0]+half,g[1:].min(),g[1:].max()

def main():
    results=[];observed=[];summary=[]
    for name,R,Y,f,tol in designs():
        n=R.shape[1];w=weights(f);obs=jack(R,Y,tol,w);observed.append([name,*obs]);print(name,obs,flush=True)
        for k in [0,n//2,n-1]:
            use=np.arange(n)!=k;i,j=np.triu_indices(n-1,1);hit=abs(R[:,use][:,i]-R[:,use][:,j])<=tol+1e-10;x=Y[:,:,use];d=abs(x[:,:,i]-x[:,:,j]).mean(0);a=w@d.mean(1);b=w@((d*hit).sum(1)/hit.sum(1));assert np.isclose(100*(1-b/a),jack(R[:,use],x,tol,w)[0]);assert obs[4]-1e-8<=100*(1-b/a)<=obs[5]+1e-8
        for beta in ([0,.2] if not tol else [0,1.5]):
            rng=np.random.default_rng(1372026+n);target=truth(R,Y,w,tol,beta);rows=[]
            for k in range(1000):
                u=R[:,rng.integers(n,size=n)];y=inject(Y[:,:,rng.integers(n,size=n)],u,beta,tol==0);rows.append([name,beta,k,target,*jack(u,y,tol,w)])
            q=pd.DataFrame(rows,columns='study beta rep truth G se lo hi min max'.split());results.append(q);summary.append([name,beta,len(q),target,q.G.mean(),q.G.std(),q.se.mean(),((q.lo<=target)&(q.hi>=target)).mean(),(q.hi-q.lo).mean()]);print(summary[-1],flush=True)
    pd.DataFrame(observed,columns='study G se lo hi min max'.split()).to_csv(out/'12_jack_real.csv',index=False);pd.concat(results).to_csv(out/'12_jack_runs.csv',index=False);pd.DataFrame(summary,columns='study beta n target mean sd mean_se coverage width'.split()).to_csv(out/'12_jack_summary.csv',index=False)
if __name__=='__main__':main()
