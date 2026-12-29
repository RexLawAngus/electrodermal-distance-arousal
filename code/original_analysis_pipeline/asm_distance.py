"""Exploratory 3Z02 analysis. Run from project root with ASM.zip and ASM_R2.zip."""
from asm_check import frame
import numpy as np, pandas as pd, hashlib, zipfile
from pathlib import Path
OUT=Path('ASM_results'); OUT.mkdir(exist_ok=True)
B=3000
SEED=20261223

def load():
    for name,md in [('ASM.zip','321d7574fb462274707ca29e0e322847'),('ASM_R2.zip','63dff69f8185a6d33c9e817fe9658927')]:
        assert hashlib.md5(Path(name).read_bytes()).hexdigest()==md
    with zipfile.ZipFile('ASM.zip') as z,zipfile.ZipFile('ASM_R2.zip') as r:
        for k in ['df_rat','SCR_clear','asm_scr_proofed']:
            p='/data/'+k+'.Rdata'; assert z.read('ASM_Adversity'+p)==r.read('ASM_AdversityR2'+p)
    def sub(n):return frame(n).query('project=="3Z02"').copy()
    a=sub('df_rat');b=sub('asm_scr_proofed');c=sub('SCR_clear');keys=['Subject','Stimulus','NumberOfTimePresented']
    assert (a.path.str.extract(r'3Z02HH(\d+)[_/]',expand=False)==a.ID.str.zfill(3)).all()
    a['Subject']='3Z02_HH_'+a.ID.str.zfill(3);a['Stimulus']='StimOnset_'+a.picture.str.removesuffix('.jpg');a['R']=a.arousal_rating.astype(int)
    assert (a.arousal=='Arousal_'+a.arousal_rating).all() and a.R.between(1,9).all()
    assert b.Subject.nunique()==500 and b.amplitudes.isna().sum()==153
    b=b.dropna(subset=['amplitudes']); assert (b.groupby('Subject').size()==72).all() and b.amplitudes.ge(0).all()
    assert (b.groupby(keys[:2]).StimulusNumber.rank()==b.NumberOfTimePresented).all()
    z=b.amplitudes.eq(0).groupby(b.Subject).sum();assert set(z[z<48].index)==set(c.Subject)
    assert b[b.Subject.isin(c.Subject)].set_index(keys).amplitudes.sort_index().equals(c.set_index(keys).amplitudes.sort_index())
    d=b.pivot(index=keys[:2],columns=keys[2],values='amplitudes').reset_index().merge(a[keys[:2]+['R']],on=keys[:2],validate='1:1')
    assert len(d)==346*36 and d.Subject.nunique()==346
    d=d[d.Stimulus.str.contains('_Att_|_Neu_')].copy();d['clear']=d.Subject.isin(c.Subject)
    assert (d.groupby('Subject').size()==24).all() and d['clear'].sum()==190*24
    print('zeros across all 72, >=48, exactly 48, all zero:',(z>=48).sum(),(z==48).sum(),(z==72).sum())
    print('coverage',d.groupby(['Stimulus','R']).size().ge(10).sum(), 'positive rates',d[[1,2]].gt(0).mean().values)
    return d

def bootweights(n,rng):
    # Row 0 is the empirical estimate. Each bootstrap replicate samples people once for all items.
    w=np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1/n),size=B)))
    t=np.column_stack([rng.multinomial(12,np.full(12,1/12),size=B) for j in range(2)])
    return w,np.vstack((np.ones(24),t))

def dist(y,r,w):
    # Within each rating group, sum w_i w_j |y_i-y_j| over distinct source IDs once.
    order=np.lexsort((y,r)); v=y[order];g=r[order];u=w[:,order]
    starts=np.r_[0,1+np.flatnonzero(np.diff(g))]; sizes=np.diff(np.r_[starts,len(y)])
    mass=np.add.reduceat(u,starts,axis=1); end=mass.cumsum(axis=1)
    rank=2*u.cumsum(axis=1)-u-np.repeat(2*end-mass,sizes,axis=1)
    num=np.einsum('ij,ij,j->i',rank,u,v);den=((mass**2).sum(axis=1)-(u**2).sum(axis=1))/2
    assert (den>0).all();return num/den

def summary(sample,metric,phase,ref,same,t,rows):
    for label,sl in [('both',slice(None)),('Att',slice(0,12)),('Neu',slice(12,None))]:
        def avg(m):return (m[:,sl]*t[:,sl]).mean(axis=1)
        a=avg(ref);b=avg(same);delta=b-a; gain=100*(1-b/a)
        rec=dict(sample=sample,metric=metric,presentation=phase,category=label)
        for key,v in [('ref',a),('same',b),('delta',delta),('gain_pct',gain)]:
            rec[key]=v[0];rec[key+'_lo'],rec[key+'_hi']=np.quantile(v[1:],[.025,.975])
        rec['fixed_delta_lo'],rec['fixed_delta_hi']=np.quantile((same-ref)[1:,sl].mean(axis=1),[.025,.975])
        rows.append(rec)

def main():
    d=load();rows=[];items=[];rep=[]
    for sample,df in [('all',d),('clear',d[d.clear])]:
        mat=lambda col:df.pivot(index='Subject',columns='Stimulus',values=col).sort_index(axis=1)
        names=mat('R').columns;assert all('_Att_' in x for x in names[:12]) and all('_Neu_' in x for x in names[12:])
        r=mat('R').to_numpy(); y1=mat(1).to_numpy();y2=mat(2).to_numpy();assert np.isfinite(y1+y2+r).all()
        n=len(r);i,j=np.triu_indices(n,1); w,t=bootweights(n,np.random.default_rng(SEED));zero=np.zeros(n)
        for metric,fn in [('stored',lambda y:y),('positive',lambda y:(y>0).astype(float)),('log1p',np.log1p)]:
            a,b=fn(y1),fn(y2);gap=np.abs(a-b); rr=(np.einsum('bi,ij->bj',w,gap)*t).mean(axis=1)/n
            rep.append([sample,metric,rr[0],*np.quantile(rr[1:],[.025,.975])]);refs=[];sames=[]
            for phase,y in enumerate([a,b],1):
                ref=[];same=[]
                for h,key in enumerate(names):
                    v=y[:,h];g=r[:,h];base=dist(v,zero,w);hit=dist(v,g,w);diff=abs(v[i]-v[j]);eq=g[i]==g[j]
                    assert np.allclose([base[0],hit[0]],[diff.mean(),diff[eq].mean()])
                    if h==0:
                        for k in [1,8,99]:
                            pw=w[k,i]*w[k,j]; assert np.allclose([base[k],hit[k]],[np.average(diff,weights=pw),np.average(diff,weights=pw*eq)])
                    items.append([sample,metric,phase,key,int(eq.sum()),base[0],hit[0],hit[0]-base[0],*np.quantile(diff[eq],[.25,.5,.75,.9])]);ref.append(base);same.append(hit)
                refs.append(np.column_stack(ref));sames.append(np.column_stack(same));summary(sample,metric,str(phase),refs[-1],sames[-1],t,rows)
            summary(sample,metric,'average_distance',np.mean(refs,axis=0),np.mean(sames,axis=0),t,rows)
            print(sample,metric,rows[-3]['gain_pct'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'estimates.csv',index=False)
    pd.DataFrame(items,columns='sample metric presentation item matching_pairs ref same delta same_q25 same_median same_q75 same_q90'.split()).to_csv(OUT/'items.csv',index=False)
    pd.DataFrame(rep,columns='sample metric repeat_gap lo hi'.split()).to_csv(OUT/'repeats.csv',index=False)
if __name__=='__main__':main()
