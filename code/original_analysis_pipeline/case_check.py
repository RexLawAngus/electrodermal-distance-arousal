import pandas as pd, numpy as np
from pathlib import Path
rows=[]
for i in range(1,31):
    f=pd.read_csv(f'CASE/annotations/sub_{i}.csv')
    assert f.jstime.is_monotonic_increasing
    for v,g in f[f.video.between(1,8)].groupby('video'):
        w=(g.jstime-g.jstime.min())//10000
        for k,h in g.groupby(w):
            if k>=1 and h.jstime.max()-h.jstime.min()>=9800:
                rows.append((i,v,int(k),h.arousal.median(),h.arousal.nunique()))
d=pd.DataFrame(rows,columns=['id','video','window','score','unique']);assert len(d.groupby(['id','video']))==240
m=d.pivot(index=['video','window'],columns='id',values='score').dropna(); print('complete windows',m.shape, 'all',len(d),'constant fraction', (d.unique==1).mean());print(m.groupby(level=0).size())
a,b=np.triu_indices(30,1);delta=abs(m.values[:,a]-m.values[:,b]);print('pair windows',delta.size)
for t in [0,.1,.25,.5]:
    hit=delta<=t+1e-10; print(t,hit.sum(),hit.mean(),np.median(hit.sum(1)),(hit.sum(0)>0).sum(), 'both5',((m.values[:,a]==5)&(m.values[:,b]==5)&hit).sum())
for s in [2,3,4,5,6,7,8]:
    n=(abs(m-s)<=.25).sum(axis=1);print(s,'windows >=5',sum(n>=5),'max',n.max(),'persons',((abs(m-s)<=.25).any()).sum())
m.to_csv('CASE/windows.csv')
if Path('CASE/physiological/sub_1.csv').exists():
    p=pd.read_csv('CASE/physiological/sub_1.csv',usecols=['daqtime','video','gsr']);print(p.shape,p.gsr.describe());print((p.groupby('video').daqtime.min()-pd.read_csv('CASE/annotations/sub_1.csv').groupby('video').jstime.min()).abs().max())
