"""Coverage: fixed empirical populations; no pair-level resampling."""
from audit12_jack import endpoint,designs,weights,np,pd,out

def margins(u,y,tol):
    if tol:k=(abs(u[:,:,None]-u[:,None,:])<=tol+1e-10).sum(2)-1
    else:k=np.take_along_axis(np.stack([(u==i).sum(1) for i in range(1,10)],1),u-1,1)-1
    a=sum(endpoint(x) for x in y)/len(y);return k,a

def mix(q,b,w):return 100*(1-(w@(q*b))/((w@q)*(w@b)))

def jk(k,a,w):
    n=k.shape[1]
    def leave(x):return np.c_[x.sum(1),x.sum(1)[:,None]-2*x]
    t=mix(leave(k),leave(a),w);se=t[1:].std()*np.sqrt(n-1);r=(1.967 if n==346 else 2.045)*se
    return t[0],se,t[0]-r,t[0]+r

def disjoint(R,Y,w,tol):
    # Average products over ordered edge pairs with four distinct people.
    n=R.shape[1];i,j=np.triu_indices(n,1);h=(abs(R[:,i]-R[:,j])<=tol+1e-10).astype(float);d=abs(Y[:,:,i]-Y[:,:,j]).mean(0);k,a=margins(R,Y,tol)
    def prod(x,y,deg,dist):return x.sum(-1)*y.sum(-1)-(deg*dist).sum(-1)+(x*y).sum(-1)
    num=w@prod(h,d,k,a);den=prod(w@h,w@d,w@k,w@a)
    if n<=10:
        mask=(i[:,None]!=i)&(i[:,None]!=j)&(j[:,None]!=i)&(j[:,None]!=j);assert np.isclose(num,w@((h@mask)*d).sum(1)) and np.isclose(den,(w@h)@mask@(w@d))
    return 100*(1-num/den)

def main():
    rng=np.random.default_rng(332);disjoint(rng.integers(1,4,(3,8)),rng.normal(size=(2,3,8)),np.ones(3)/3,0)
    rows=[];summ=[];observed=[]
    for name,R,Y,f,tol in designs():
        n=R.shape[1];w=weights(f);k,a=margins(R,Y,tol);obs=jk(k,a,w);target=mix((k.sum(1)+n)/n**2,a.sum(1)/n**2,w)
        obs4=disjoint(R,Y,w,tol);observed.append([name,*obs,obs4]);print(observed[-1],flush=True)
        orig=pd.read_csv(out/'11_layer_jack.csv');assert np.allclose([obs[0],*obs[2:]],orig[(orig.study==name)&(orig.term=='mix')][['value','lo','hi']].values[0])
        for mode in ['paired','independent']:
            rng=np.random.default_rng(182026+n+int(mode=='paired'));data=[]
            for rep in range(1000):
                s=rng.integers(n,size=n);t=s if mode=='paired' else rng.integers(n,size=n);data.append(jk(*margins(R[:,s],Y[:,:,t],tol),w))
            vals,se,lo,hi=np.array(data).T;coverage=((lo<=target)&(target<=hi)).mean();summ.append([name,mode,len(vals),target,vals.mean(),vals.std(ddof=1),se.mean(),coverage,np.sqrt(coverage*(1-coverage)/len(vals)),(hi-lo).mean()]);print(summ[-1],flush=True)
            rows.extend([[name,mode,i,target,*rec] for i,rec in enumerate(data)])
    for filename,records,cols in [('mix',observed,'study observed se lo hi disjoint'),('coverage',summ,'study mode N target mean sd mean_se coverage mcse width'),('runs',rows,'study mode rep target mix se lo hi')]:pd.DataFrame(records,columns=cols.split()).to_csv(out/f'18_{filename}.csv',index=False)
if __name__=='__main__':main()
