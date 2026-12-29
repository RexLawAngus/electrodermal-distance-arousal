"""Independent checks of population targets, permutation kernels and reported summaries."""
from audit12 import truth,inject,weights,designs,out,np,pd
from itertools import product

def test():
    rng=np.random.default_rng(15)
    for tol,beta in [(0,.2),(.25,1.5)]:
        n=6;R=rng.integers(1,5,(3,n)).astype(float);Y=rng.normal(size=(1 if tol else 2,3,n));w=np.array([.2,.3,.5]);i,j=np.triu_indices(n,1)
        if tol:R/=5
        else:Y=np.maximum(0,Y)
        result=[]
        for u,y in zip(R,Y.transpose(1,0,2)):
            vals=[]
            for a,b,c,d in product(range(n),repeat=4):
                x=inject(y[:,b],u[a],beta,not tol);z=inject(y[:,d],u[c],beta,not tol);vals.append((np.mean(abs(x-z)),abs(u[a]-u[c])<=tol))
            result.append([np.mean([x for x,h in vals]),np.mean([x for x,h in vals if h])])
        D,S=w@np.array(result);assert np.isclose(100*(1-S/D),truth(R,Y,w,tol,beta))
    for name,R,Y,f,tol in designs():
        w=weights(f);v=pd.read_csv(out/f'11_{name}.csv');p=w*v.share;p/=p.sum();b=w@v.ref
        c=100*((w-p)@v.ref)/b;h=100*(p@(v.ref-v.matched))/b;assert np.isclose(c+h,100*(1-p@v.matched/b));print(name,'layer mix, within, total',c,h,c+h)
        z=pd.read_csv(out/'12_order.csv')[name].to_numpy();print('restricted equal tail',2*min((z>=z[0]-1e-10).mean(),(z<=z[0]+1e-10).mean()))
        if tol:
            i,j=np.triu_indices(30,1);x=Y[0].T;hit=abs(R[:,i]-R[:,j]).T<=tol+1e-10;coef=hit*(w/hit.sum(0));base=abs(x[i]-x[j]).mean(0)@w
            for _ in range(8):
                p=rng.permutation(30);a=x[p];fast=100*(1-(abs(a[i]-a[j])*coef).sum()/base);inv=np.argsort(p);q=R[:,inv];d=abs(x[i]-x[j]);mask=abs(q[:,i]-q[:,j]).T<=tol+1e-10;assert np.isclose(fast,100*(1-((d*mask).sum(0)/mask.sum(0))@w/base))
    print('checks passed')
if __name__=='__main__':test()
