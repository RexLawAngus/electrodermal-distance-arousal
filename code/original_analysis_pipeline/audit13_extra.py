from audit13 import *
from case_validate import estimate

def lattice():
    d=frame('asm_scr_proofed');rows=[]
    for k,g in d[d.amplitudes>0].groupby('project'):
        for step in [1000/16384,25/16384]:
            x=g.amplitudes;err=abs(x-step*np.rint(x/step));rows.append([k,step,len(x),(err<=.000101).mean(),err.quantile(.99),err.max(),(err<=.000101).groupby(g.Subject).mean().min()])
    q=pd.DataFrame(rows,columns='project grid positives fraction q99 max min_person_fraction'.split());print(q);q.to_csv(out/'13_grid.csv',index=False)

def check():
    q=pd.read_csv(out/'13_segments.csv');z=q.query('segment>0').set_index(['film','segment','person']).sort_index();assert z.index.droplevel(2).unique().equals(windows.index.set_names(['film','segment']));a=np.load('CASE_results/features.npz')['change'];keep=np.diff(vid)==0;rows=[]
    for k,x in [('arousal',r),('change',a)]:
        for y in [x,x-np.stack([x[vid==v].mean(0) for v in vid])]:rows.append([k,np.corrcoef(y[:-1][keep].flatten(),y[1:][keep].flatten())[0,1]])
    print(rows);pd.DataFrame(rows,columns=['signal','lag1'],index=['raw','person_film_centered']*2).to_csv(out/'13_lag.csv')
    res=[]
    for k,mask in [('high',z.above60>0),('drift',abs(z.drift)>2),('jump_0.5',z.maxjump>.5),('jump_2',z.maxjump>2)]:
        base=q.query('segment==-1').pivot(index='film',columns='person',values='maxjump').loc[vid].to_numpy();bad=mask.to_numpy().reshape(a.shape)
        if k.startswith('jump'):bad=bad|(base>float(k.split('_')[1]))
        rec=estimate(k,np.where(bad,np.nan,a));rec['masked']=bad.sum();res.append(rec)
    print(pd.DataFrame(res).to_string(index=False));pd.DataFrame(res).to_csv(out/'13_masks.csv',index=False)
if __name__=='__main__':lattice();check()
