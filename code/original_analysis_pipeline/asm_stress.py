"""Post-plan diagnostic: preserve empirical item margins and paired SCR values; synthetic reassignment of scores."""
from asm_validation import gains,load,OUT,np,pd

def corr(y,r):
    u=y-y.mean(-1,keepdims=True);v=r-r.mean(-1,keepdims=True)
    return (v*u).sum((-1,-2))/np.sqrt((u*u).sum()*(v*v).sum((-1,-2)))

def main():
    df=load();mat=lambda col:df.pivot(index='Stimulus',columns='Subject',values=col).to_numpy();r=mat('R');y=np.stack([mat(1),mat(2)])[None];mu=y.mean(1)[0]
    rank=pd.DataFrame(mu).rank(axis=1,method='average').to_numpy();rank=(rank-rank.mean(-1,keepdims=True))/rank.std(-1,keepdims=True);sr=np.sort(r);rng=np.random.default_rng(20261228);rows=[]
    for b in range(10):
        noise=rng.normal(size=(20,*r.shape))
        for alpha in [0,.25,.5,.75,1]:
            score=rank*alpha+noise*max(1e-9,np.sqrt(1-alpha*alpha));idx=score.argsort(axis=-1);rr=np.empty_like(idx);np.put_along_axis(rr,idx,np.broadcast_to(sr,idx.shape),axis=-1)
            assert (np.sort(rr)==sr).all();g=gains(rr,y);cr=corr(mu,rr)
            for name,sl in [('all',slice(None)),('Att',slice(0,12)),('Neu',slice(12,None))]:
                gg=g if name=='all' else gains(rr[:,sl],y[:,:,sl]);cc=cr if name=='all' else corr(mu[sl],rr[:,sl]);rows.extend(zip([alpha]*len(gg),[name]*len(gg),gg,cc))
    x=pd.DataFrame(rows,columns=['rank_weight','group','G_pct','r_within_picture']);out=x.groupby(['rank_weight','group']).agg(G_mean=('G_pct','mean'),q025=('G_pct',lambda x:x.quantile(.025)),q975=('G_pct',lambda x:x.quantile(.975)),r_mean=('r_within_picture','mean')).reset_index();print(out.round(4).to_string(index=False));out.to_csv(OUT/'empirical_stress.csv',index=False)
if __name__=='__main__':main()
