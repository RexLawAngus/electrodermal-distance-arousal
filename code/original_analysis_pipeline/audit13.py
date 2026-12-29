"""Exploratory signal audit. Thresholds flag records for review, not physiological cutoffs."""
from audit11 import *
from asm_check import frame
from asm_validation import gains
from case_validate import windows,estimate

def stats(x):
    assert np.isfinite(x).all();d=abs(np.diff(x));pos=x[x>0];assert len(pos)>0
    runs=np.diff(np.r_[0,np.flatnonzero(d!=0)+1,len(x)]);a,b=np.array_split(x,2)
    return [len(x),(x<0).sum(),(x==0).sum(),x.min(),x.max(),(x>60).sum(),(d>1).sum(),d.max(),runs.max(),max((x==x.min()).sum(),(x==x.max()).sum()),np.median(b)-np.median(a),np.median(pos),np.quantile(x,.99)-np.quantile(x,.01)]

def case():
    rows=[];cols='n neg zero min max above60 jump maxjump flat extreme_n drift med spread'.split();z=np.load('CASE_results/features.npz');a=z['change'];level=z['level'];early=a.copy();late=a.copy();fast=a.copy();clean=a.copy();raw=a.copy();whole=[]
    for s in range(30):
        with np.load(f'CASE/eda/{s+1}.npz') as p:t,g,v=p['t'],p['g'],p['v'];crc=int(p['crc'])
        assert np.isfinite(g).all() and np.all(np.diff(t)>=0);whole.append([s+1,len(g),crc,np.min(np.diff(t)),np.max(np.diff(t)),(g<0).sum(),g.min(),g.max()]);df=pd.read_csv(f'CASE/annotations/sub_{s+1}.csv')
        def segment(start,stop,code):
            l,h=t.searchsorted([start,stop]);return g[l:h][v[l:h]==code]
        def add(k,x):
            vec=stats(x);rows.append([s+1,m,k,*vec]);return vec[11],bool(vec[1]+vec[2]+vec[6] or vec[8]>=1000)
        for m in range(1,9):
            start=df.loc[df.video==m,'jstime'].min();x=segment(start-30000,start,11);base,bad=add(-1,x);add(0,g[v==m]);b1,b2=[np.median(y[y>0]) for y in np.array_split(x,2)]
            for h in np.flatnonzero(vid==m):
                k=windows.index[h][1];ts=start+k*10000;y=segment(ts,ts+10000,m);mu,flag=add(k,y);assert np.allclose([mu,mu-base],[level[h,s],a[h,s]])
                early[h,s]=mu-b1;late[h,s]=mu-b2;raw[h,s]=np.median(y)-np.median(x)
                if flag or bad:clean[h,s]=np.nan
                # Robust 100 ms bins, positive portion of 1s changes, overlapping within each window
                bins=np.array([np.median(j[j>0]) for j in np.array_split(y,100)]);assert np.isfinite(bins).all();fast[h,s]=np.maximum(bins[10:]-bins[:-10],0).mean()
    q=pd.DataFrame(rows,columns=['person','film','segment']+cols);q.to_csv(out/'13_segments.csv',index=False);pd.DataFrame(whole,columns='id n crc dt_min dt_max negatives min max'.split()).to_csv(out/'13_files.csv',index=False)
    for group in [q[q.segment==-1],q[q.segment==0],q[q.segment>0]]:
        print(len(group),group[['neg','zero','above60','jump']].sum().to_dict(),(group[['neg','zero','above60','jump']]>0).sum().to_dict(),group[['maxjump','flat','extreme_n','max']].max().to_dict(),group['min'].min(),group.drift.abs().quantile([.5,.95,1]).values)
    print('masked',np.isnan(clean).sum(),'base correlation',np.corrcoef((level-early)[np.r_[True,np.diff(vid)!=0]].flatten(),(level-late)[np.r_[True,np.diff(vid)!=0]].flatten())[0,1]);res=pd.DataFrame([estimate(k,x) for k,x in [('reconstructed',a),('early',early),('late',late),('signed',raw),('flag_mask',clean),('rise',fast)]]);print(res.to_string(index=False));res.to_csv(out/'13_case.csv',index=False)

def asm():
    d=frame('asm_scr_proofed');a=d.groupby('project').amplitudes.agg(['size','count','max',lambda x:(x==0).sum(),lambda x:x[x>0].min(),lambda x:x[x>0].median()]);a.columns=['rows','valid','max','zeros','positive_min','positive_median'];print(a);a.to_csv(out/'13_units.csv')
    _,u,y,_,_=next(designs());mu=y.mean((0,1));sd=y.std((0,1));print('constant',sum(sd==0),'zeros',(y==0).sum());ok=sd>0;res=[]
    for label,x in [('raw',y),('rank',np.stack([pd.DataFrame(t).rank(axis=1).values for t in y])),('raw_variable',y[:,:,ok]),('within_z',(y[:,:,ok]-mu[ok])/sd[ok])]:
        rec=u if x.shape[-1]==346 else u[:,ok];res.append([label,x.shape[-1],gains(rec[None],x[None])[0],np.corrcoef(x[0].flatten(),x[1].flatten())[0,1],np.corrcoef(x[0].mean(0),x[1].mean(0))[0,1] if label!='within_z' else np.nan])
    q=pd.DataFrame(res,columns='metric n G repeat_r person_mean_r'.split());print(q);q.to_csv(out/'13_asm.csv',index=False)
if __name__=='__main__':asm();case()
