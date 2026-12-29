"""Descriptive estimands, not independent correlations or inference."""
from asm_distance import load, np, pd, OUT

def estimates(r,y):
    def norm(a,b): return np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
    def person(x):return x-x.mean(1,keepdims=True)
    def picture(x):return x-x.mean(0,keepdims=True)
    def both(x):return picture(person(x))
    assert np.allclose(both(y),person(picture(y)))
    values=[norm(fn(r),fn(y)) for fn in [person,picture,both]]
    for axis in [0,1]:
        a,b=r.mean(axis),y.mean(axis);rho=np.corrcoef(a,b)[0,1]
        assert np.isclose(rho,norm(a-a.mean(),b-b.mean()));values.append(rho)
    assert np.isclose((person(r)*person(y)).sum(),(both(r)*both(y)).sum()+len(r)*((r.mean(0)-r.mean())*(y.mean(0)-y.mean())).sum())
    return values

if __name__=='__main__':
    d=load();mat=lambda c:d.pivot(index='Subject',columns='Stimulus',values=c)
    ratings=mat('R');r=ratings.to_numpy();assert r.shape==(346,24);out=[]
    for metric,f in [('stored',lambda x:x),('log1p',np.log1p),('positive',lambda x:(x>0).astype(float))]:
        a,b=f(mat(1).to_numpy()),f(mat(2).to_numpy())
        for phase,y in [('first',a),('second',b),('mean',(a+b)/2)]:
            for group in ['all','Att','Neu']:
                idx=ratings.columns.str.contains(group if group!='all' else 'StimOnset');assert idx.sum()==(24 if group=='all' else 12)
                out.append([metric,phase,group,*estimates(r[:,idx],y[:,idx])])
    results=pd.DataFrame(out,columns='metric phase group within_person within_picture double_center picture_means person_means'.split());assert np.isfinite(results.iloc[:,3:]).all().all();results.to_csv(OUT/'levels.csv',index=False);print(results.query('phase=="mean"').round(4).to_string(index=False))
