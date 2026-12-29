"""Fixed images. Paired across presentations. No attribution of residuals to noise."""
from audit11 import designs,out,np,pd

def moments(y,h):
    # (2,n,k), (replicates,n) weights normalized to one
    x,z=y;mx=h@x;mz=h@z
    def cov(a,b,ma,mb):return h@(a*b).mean(1)-(ma*mb).mean(1)
    a=cov(x,x,mx,mx);b=cov(z,z,mz,mz);c=cov(x,z,mx,mz)
    return np.stack([a,b,c],1)

def calc(y,h):
    n,k=y.shape[1:];assert k==24
    person=y.mean(2,keepdims=True);cat=y.reshape(2,n,2,12).mean(3);total=moments(y,h);p=moments(person,h);pc=moments(cat,h)
    assert np.allclose(total-p,moments(y-person,h))
    assert np.allclose(total-pc,moments(y-np.repeat(cat,12,axis=2),h))
    # Compare same image with an independent different image of the same category.
    diff=(12*pc-total)/11
    values={}
    for key,u in [('total',total),('person',p),('category_contrast',pc-p),('image_residual',total-pc),('after_person',total-p)]:
        a,b,c=u.T;values[key+'_r']=c/np.sqrt(a*b);values[key+'_cov']=c;values[key+'_share']=(a+b)/total[:,:2].sum(1);values[key+'_stable']=2*c/total[:,:2].sum(1)
    values['same_minus_other']=(total[:,2]-diff[:,2])/np.sqrt(total[:,0]*total[:,1]);values['other']=diff[:,2]/np.sqrt(total[:,0]*total[:,1]);values['shift']=h@(y[1]-y[0]).mean(1)
    assert np.allclose(values['same_minus_other']+values['other'],values['total_r'])
    a,b=y-y.mean(1,keepdims=True);cross=a.T@b/n;mask=(np.arange(k)[:,None]//12==np.arange(k)//12)&~np.eye(k,dtype=bool)
    assert np.allclose([np.diag(cross).mean(),cross[mask].mean()],[total[0,2],diff[0,2]])
    return values

def main():
    _,_,Y,_,_=next(designs());n=Y.shape[2];rng=np.random.default_rng(171226);h=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,3000)])/n;rows=[]
    for key,y in [('raw',Y),('positive',(Y>0).astype(float)),('rank',np.stack([pd.DataFrame(x).rank(axis=1).values for x in Y]))]:
        vals=calc(y.transpose(0,2,1),h)
        for term,v in vals.items():rows.append([key,term,v[0],*np.quantile(v[1:],[.025,.975])])
    q=pd.DataFrame(rows,columns='metric term value lo hi'.split());q.to_csv(out/'17_repeat.csv',index=False);print(q.query('metric=="raw" or term in ["total_r","person_r","image_residual_r","same_minus_other"]').round(5).to_string(index=False))
    x=np.arange(n)[:,None]+np.zeros((n,24));res=np.tile(np.arange(12)-5.5,2)*x/100
    a=calc(np.stack([x+res+x*np.repeat([0,.2],12),x+res+x*np.repeat([0,.2],12)]),h[:1]);assert np.isclose(a['total_r'],1) and np.isclose(a['image_residual_r'],1)
if __name__=='__main__':main()
