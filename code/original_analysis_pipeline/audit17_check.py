from audit11 import designs,weights,out,np,pd

def inner(x,y):
    n=len(x);a=abs(x[:,None]-x);b=abs(y[:,None]-y)
    return ((a*b).sum()-2*(a.sum(1)@b.sum(1))/(n-2)+a.sum()*b.sum()/((n-1)*(n-2)))/(n*(n-3))
for name,R,Y,f,tol in designs():
    v=np.array([[inner(x,y),inner(x,x),inner(y,y)] for t in Y for x,y in zip(R,t)]);num,a,b=weights(f)@v.reshape(len(Y),len(f),3).mean(0);stat=num/(a*b)**.5
    for k in [0,1]:
        p=pd.read_csv(out/f'16_{name}_{k}.csv').stat;assert len(p)==5000 and np.isclose(stat,p[0]);print(name,k,stat,(p>=p[0]-1e-13).mean())
    if not tol:
        q=pd.read_csv(out/'17_repeat.csv').query('metric=="raw"').set_index('term').value
        x=Y-Y.mean(2,keepdims=True);m=x.reshape(2,2,12,-1);z=m-m.mean(2,keepdims=True)
        for key,y in [('total',x),('person',x.mean(1)),('image_residual',z)]:assert np.isclose(np.corrcoef(y.reshape(2,-1))[0,1],q[key+'_r'])
        print('verified repeat correlations');assert np.isclose(q.person_share+q.category_contrast_share+q.image_residual_share,1)
