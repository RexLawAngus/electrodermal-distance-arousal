"""Known population examples and within-film counterfactual rearrangements."""
from audit18_calibrate import mix,weights,np,pd,out

def main():
    rows=[];w=np.ones(2)/2
    # Independent R and P within each stratum. Exact match for binary R.
    for high in [.5,.65,.8,.95,1.]:
        q=np.array([.5,high**2+(1-high)**2])
        for shape in ['binary','uniform','exponential','zero_exponential']:
            for ratio in [.25,.5,1,2,4]:
                b=np.array([.1,.1*ratio]);p=(1-np.sqrt(1-2*b))/2
                if shape=='binary':params=p;D=2*p*(1-p)
                if shape=='uniform':params=3*b;D=params/3
                if shape=='exponential':params=b;D=params
                if shape=='zero_exponential':
                    # 60% zero; otherwise exponential with specified mean
                    params=b/(1-.6**2);D=params*(.4**2+2*.6*.4)
                value=mix(q,D,w);formula=100*(q[1]-q[0])/(q.sum())*(1-ratio)/(1+ratio);assert np.isclose(value,formula)
                rows.append([shape,high,*q,ratio,*params,*D,value])
    pd.DataFrame(rows,columns='distribution score_prob q1 q2 distance_ratio param1 param2 b1 b2 mix'.split()).to_csv(out/'18_boundary.csv',index=False)
    align=[]
    for name in ['ASM','CASE']:
        a=pd.read_csv(out/f'11_{name}.csv');q=a.share.to_numpy();b=a.ref.to_numpy();w=a.w.to_numpy();g=a.cluster.to_numpy() if name=='CASE' else np.arange(len(a))//12
        for rule in ['observed','constant_q','constant_b','same_order','opposite_order','within_flat_q']:
            x=q.copy();y=b.copy()
            if rule=='constant_q':x[:]=w@q
            if rule=='constant_b':y[:]=w@b
            for k in np.unique(g):
                idx=np.flatnonzero(g==k);idx=idx[np.argsort(b[idx])];assert np.allclose(w[idx],w[idx[0]])
                if rule=='within_flat_q':x[idx]=q[idx].mean()
                if rule in ('same_order','opposite_order'):x[idx]=np.sort(q[idx])[::1 if rule=='same_order' else -1]
            rho=0 if np.ptp(x)<1e-10 or np.ptp(y)<1e-10 else np.sum(w*(x-w@x)*(y-w@y))/np.sqrt((w@(x-w@x)**2)*(w@(y-w@y)**2))
            cv=lambda t:np.sqrt(w@(t-w@t)**2)/(w@t)
            effect=mix(x,y,w);assert np.isclose(effect,-100*rho*cv(x)*cv(y));align.append([name,rule,effect,rho if np.ptp(x)*np.ptp(y)>0 else np.nan,cv(x),cv(y)])
    z=pd.DataFrame(align,columns='study scenario mix weighted_r cv_q cv_b'.split());print(z.round(5).to_string(index=False));z.to_csv(out/'18_align.csv',index=False)
if __name__=='__main__':main()
