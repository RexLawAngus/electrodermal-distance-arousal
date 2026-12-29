"""Descriptive checks only; all pairwise comparisons within picture and presentation."""
from asm_distance import load, OUT, pd, np

def main():
    data=load();rows=[]
    for key,d in data.groupby('Stimulus'):
        g=d.R.to_numpy();i,j=np.triu_indices(len(g),1);hit=g[i]==g[j]
        for t in [1,2]:
            a=d[t].to_numpy();v=np.abs(a[i]-a[j]);positive=(a[i]>0)&(a[j]>0)
            # Use the same set of eligible anchors for both comparisons, giving each person one vote.
            m=np.abs(a[:,None]-a);eq=g[:,None]==g;np.fill_diagonal(eq,False);use=eq.sum(1)>0
            anchor=(m*eq).sum(1)[use]/eq.sum(1)[use]; baseline=m.sum(1)[use]/(len(a)-1)
            rows.append([key,t,hit.mean(),v[hit].mean(),v.mean(),anchor.mean(),baseline.mean(),use.sum(),v[positive&hit].mean(),v[positive].mean(),(positive&hit).sum(),(v[hit]==0).mean(),(v==0).mean()])
    x=pd.DataFrame(rows,columns='item phase share same ref anchor_same anchor_ref eligible positive_same positive_ref positive_pairs tie_same tie_ref'.split())
    q=pd.read_csv(OUT/'items.csv').query('metric=="stored" and sample=="all"').sort_values(['item','presentation'])
    assert np.allclose(q[['same','ref']],x[['same','ref']]);print(x.groupby('phase').mean(numeric_only=True).round(5).to_string());print('min positive pairs',x.positive_pairs.min())
    for prefix in ['','anchor_','positive_']:
        a=x[prefix+'same'];b=x[prefix+'ref'];print(prefix,100*(1-a.mean()/b.mean()))
    per=x.groupby('item')[['same','ref']].mean();leave=per.sum()-per;gain=100*(1-leave.same/leave.ref);print('leave-one range',gain.min(),gain.max(),'n lower',(per.same<per.ref).sum())
    x.to_csv(OUT/'sensitivity.csv',index=False)
if __name__=='__main__':main()
