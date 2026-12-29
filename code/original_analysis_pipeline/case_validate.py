"""CASE pre-specified estimates. Inputs from case_collect.py and case_check.py."""
from pathlib import Path
import numpy as np,pandas as pd
OUT=Path('CASE_results');OUT.mkdir(exist_ok=True)
plan=next(Path('.').glob('08 CASE*.md'))
import hashlib
assert hashlib.sha256(plan.read_bytes()).hexdigest().upper()=='C4950DC9D5F42E071E17E0A0E46E3919AF501D8ED345F990BCF63E8E5A544B87'
windows=pd.read_csv('CASE/windows.csv',index_col=[0,1]);assert windows.shape==(114,30) and list(map(int,windows.columns))==list(range(1,31))
vid=windows.index.get_level_values(0).to_numpy();r=windows.to_numpy();i,j=np.triu_indices(30,1)

def extract():
    a=np.full(r.shape,np.nan);b=a.copy();c=a.copy();stats=[]
    for person in range(30):
        fn=f'sub_{person+1}.csv';df=pd.read_csv('CASE/annotations/'+fn)
        with np.load(f'CASE/eda/{person+1}.npz') as p:t,g,v=p['t'],p['g'],p['v']
        def measure(start,duration,code):
            l,h=t.searchsorted([start,start+duration]);x=g[l:h];x=x[(v[l:h]==code)&np.isfinite(x)&(x>0)]
            if len(x)<duration*.95:return np.nan,len(x),False
            return np.median(x),len(x),np.ptp(x)==0
        for movie in range(1,9):
            start=df.loc[df.video==movie,'jstime'].min();base,n,flat=measure(start-30000,30000,11);first=t[np.flatnonzero(v==movie)[0]];vals=g[v==movie]
            flags=0;mincount=100000
            for h in np.flatnonzero(vid==movie):
                ts=start+10000*windows.index[h][1];x,num,flag=measure(ts,10000,movie);y,_,_=measure(ts+2000,10000,movie)
                a[h,person]=x-base;b[h,person]=y-base;c[h,person]=x;flags+=int(flag);mincount=min(mincount,num)
            stats.append([person+1,movie,first-start,n,base,flat,len(vals),np.nanmin(vals),np.nanmax(vals),mincount,flags,np.isfinite(a[vid==movie,person]).sum()])
    qc=pd.DataFrame(stats,columns='subject video start_diff_ms baseline_n baseline_uS flat_base n_samples min_uS max_uS min_window_n flat_windows usable'.split());qc.to_csv(OUT/'quality.csv',index=False)
    print('quality',qc[['start_diff_ms','baseline_n','min_uS','max_uS','min_window_n','flat_windows','usable']].agg(['min','max','sum']).to_string(),flush=True)
    np.savez_compressed(OUT/'features.npz',change=a,lag=b,level=c);return a,b,c

def pair_info(a,threshold,exclude):
    diff=abs(a[:,i]-a[:,j]);ok=np.isfinite(diff);hit=abs(r[:,i]-r[:,j])<=threshold+1e-10
    if exclude:ok&=~((r[:,i]==5)&(r[:,j]==5))
    hit&=ok;use=(np.isfinite(a).sum(1)>=20)&(hit.sum(1)>=10);return np.nan_to_num(diff[use]),ok[use],hit[use],vid[use],use

def group(x,v):
    return np.stack([np.nanmean(x[...,v==k],axis=-1) for k in np.unique(v)],axis=-1)

def estimate(name,a,tol=.25,exclude=False):
    diff,ok,hit,v,use=pair_info(a,tol,exclude);assert len(v)>0
    ref=(diff*ok).sum(1)/ok.sum(1);near=(diff*hit).sum(1)/hit.sum(1);d0=group(ref,v);d1=group(near,v)
    row=dict(variant=name,nwin=len(v),nfilm=len(d0),pairs=ok.sum(),matched=hit.sum(),D0=d0.mean(),D1=d1.mean(),delta=(d1-d0).mean(),G=100*(1-d1.mean()/d0.mean()))
    if name=='main':
        assert len(v)>=80 and len(d0)>=6
        pd.DataFrame({'film':np.unique(v),'D0':d0,'D1':d1,'G':100*(1-d1/d0),'G_without':100*(1-(d1.sum()-d1)/(d0.sum()-d0))}).to_csv(OUT/'films.csv',index=False)
        pd.DataFrame(dict(film=v,window=windows.index.get_level_values(1)[use],valid_pairs=ok.sum(1),matched=hit.sum(1),D0=ref,D1=near)).to_csv(OUT/'windows.csv',index=False)
    return row

def ratio(x,y):return np.divide(x,y,out=np.full(x.shape,np.nan),where=y>0)

def infer(a,point):
    diff,ok,hit,v,use=pair_info(a,.25,False);f=len(np.unique(v));n=3000;rng=np.random.default_rng(20261226)
    w=rng.multinomial(30,[1/30]*30,n);fw=rng.multinomial(f,[1/f]*f,n);pw=(w[:,i]*w[:,j]).astype(float)
    def avg(mask):return ratio(pw@(diff*mask).T,pw@mask.T.astype(float))
    base=avg(ok);near=avg(hit);base[~np.isfinite(near)]=np.nan;print('boot skipped window count',np.isnan(near).sum(),n*len(v))
    x=group(base,v);y=group(near,v);out={}
    for key,weight in [('joint',fw),('fixed',np.ones_like(fw))]:
        d0=(x*weight).mean(1);d1=(y*weight).mean(1);out[key+'_G']=100*(1-d1/d0);out[key+'_delta']=d1-d0
    boot=pd.DataFrame(out);boot.to_csv(OUT/'bootstrap.csv',index=False);print('boot',boot.quantile([.025,.975]).to_string(),boot.isna().sum().to_dict(),flush=True)
    rng=np.random.default_rng(20261227);res=[];bad=0
    for start in range(0,4999,50):
        p=np.stack([rng.permutation(30) for _ in range(min(50,4999-start))]);q=r[use][:,p].transpose(1,0,2);mask=(abs(q[:,:,i]-q[:,:,j])<=.25+1e-10)&ok
        den=mask.sum(2);bad+=np.sum(den==0);means=ratio((mask*diff).sum(2),den);g=100*(1-group(means,v).mean(1)/point['D0']);g[(den==0).any(1)]=np.nan;res.extend(g)
    np.savetxt(OUT/'permutation.csv',res,header='G_pct',comments='');vals=np.array(res);vals=vals[np.isfinite(vals)];print('perm',len(vals),'empty windows',bad,'null mean',vals.mean(),np.quantile(vals,[.025,.975]),'p',(1+np.sum(abs(vals)>=abs(point['G'])))/(1+len(vals)))
if __name__=='__main__':
    a,b,c=extract();res=pd.DataFrame([estimate('main',a),estimate('tight',a,.1),estimate('wide',a,.5),estimate('no_both5',a,exclude=True),estimate('lag2',b),estimate('no_baseline',c)]);print(res.to_string(index=False),flush=True);res.to_csv(OUT/'estimates.csv',index=False);infer(a,res.iloc[0])
