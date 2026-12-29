"""Independent direct checks plus post-result diagnostics of the two salient exceptions."""
from audit11 import designs,weights,np,pd,out,load
from case_validate import windows

def verify():
    q=pd.read_csv(out/'18_variants.csv');assert len(q)==64 and not q.isna().any().any();assert np.allclose(q.pooled,q.mix+q.within) and np.allclose(q.mix,q.between+q.inside)
    runs=pd.read_csv(out/'18_runs.csv');assert len(runs)==4000 and not runs.isna().any().any()
    for row in pd.read_csv(out/'18_coverage.csv').itertuples():
        t=runs[(runs.study==row.study)&(runs['mode']==row.mode)];assert len(t)==1000 and np.isclose(t.target.between(t.lo,t.hi).mean(),row.coverage)
    for name,R,Y,f,tol in designs():
        n=R.shape[1];w=weights(f);tot=np.zeros(5)
        for r,x,p in zip(R,Y.transpose(1,0,2),w):
            D=np.mean([abs(u[:,None]-u) for u in x],axis=0);H=abs(r[:,None]-r)<=tol+1e-10;np.fill_diagonal(H,False);B=D.sum()/(n*(n-1));M=D[H].mean();Q=H.sum()/(n*(n-1));tot+=p*np.array([B,M,Q,B*Q,M*Q])
        b,m,t,bq,mq=tot;g=100*(1-np.array([m,mq/t,bq/t])/b);base=q[(q.study==name)&(q.variant.isin(['all_raw','main']))&(q.tol==tol)].iloc[0];assert np.allclose(g,[base.fixed,base.pooled,base.mix]);z=pd.read_csv(out/f'18_{name}_perm.csv');assert np.allclose(z.pooled-z.within,g[2]) and len(z)==5000
        print(name,'direct',g,'n>=10',sum(z.pooled.iloc[1:]>=10),'perms',len(z)-1)
    a=pd.read_csv(out/'18_boundary.csv');assert len(a)==100 and a.mix.min()<0<a.mix.max() and np.allclose(a[a.distance_ratio==1].mix,0)

def diagnose():
    data=load();rows=[]
    for sample,d in [('all',data),('clear',data[data.clear])]:
        for pic,frame in d.groupby('Stimulus'):
            n=len(frame);freq=frame.R.value_counts();q=(freq*(freq-1)).sum()/(n*(n-1));p=(frame[[1,2]]>0).mean().values;b=(2*n*p*(1-p)/(n-1)).mean();rows.append([sample,pic,'Att' if '_Att_' in pic else 'Neu',q,*p,b])
    a=pd.DataFrame(rows,columns='sample picture category q first second disagreement'.split());a.to_csv(out/'18_binary.csv',index=False);print(a.groupby(['sample','category']).mean(numeric_only=True).round(4))
    for sample,x in a.groupby('sample'):
        c=100*(1-np.average(x.disagreement,weights=x.q)/x.disagreement.mean());z=pd.read_csv(out/'18_variants.csv');assert np.isclose(c,z.loc[(z.variant==sample+'_positive')&(z.tol==0),'mix'].iloc[0])
    a=pd.read_csv(out/'11_CASE.csv');a['window']=windows.index.get_level_values(1);a['half']=a.groupby('cluster').window.transform(lambda s:np.where(s<=s.median(),'early','late'));rows=[]
    for label,b in [('change',a.ref),('level',None)]:
        if b is None:
            x=np.load('CASE_results/features.npz')['level'];i,j=np.triu_indices(30,1);b=abs(x[:,i]-x[:,j]).mean(1)
        a['distance']=b;w=a.w;v=w*a.share/(w@a.share);base=w@b
        def between(keys):
            return 100*sum((w[ix].sum()-v[ix].sum())*np.average(a.distance[ix],weights=w[ix]) for ix in a.groupby(keys).groups.values())/base
        film=between('cluster');both=between(['cluster','half']);mix=100*(1-v@b/base);print(label,'film,half,rest',film,both-film,mix-both)
        for keys,part in a.groupby(['cluster','half']):rows.append([label,*keys,len(part),part.share.mean(),part.distance.mean(),film,both-film,mix-both])
    z=pd.DataFrame(rows,columns='feature film half windows q distance film_term half_term residual_term'.split());z.to_csv(out/'18_time.csv',index=False);print(z.groupby(['feature','half'])[['q','distance']].mean())
if __name__=='__main__':verify();diagnose()
