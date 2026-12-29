from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1];D=P/'data'
def read(fn):return pd.read_csv(D/(fn+'.csv'))
def quant(x):return np.quantile(x,[.025,.975])
def build():
    a=read('ASM_results/estimates').query('sample=="all" and presentation=="average_distance" and category=="both" and metric=="stored"').iloc[0];c=read('CASE_results/estimates').iloc[0];boot=read('CASE_results/bootstrap');assert len(boot)==3000
    rows=[]
    for s in ['ASM','CASE']:
        asm=s=='ASM';r=read('audit_results/18_null').set_index('study').loc[s];j=read('audit_results/12_jack_real').set_index('study').loc[s];z=read('audit_results/18_mix').set_index('study').loc[s];v=read('audit_results/18_variants').query('study==@s and variant in ["all_raw","main"] and tol in [0,0.25]').iloc[0];d0,d1=(a.ref,a.same) if asm else (c.D0,c.D1);g=100*(1-d1/d0);p=read(s+'_results/permutation').G_pct;assert len(p)==4999;pv=(1+(p.abs()>=abs(g)).sum())/5000
        joint=[a.gain_pct_lo,a.gain_pct_hi] if asm else quant(boot.joint_G);fixed=quant(read('audit_results/12_fixed').G if asm else boot.fixed_G);dl=[a.delta_lo,a.delta_hi] if asm else quant(boot.joint_delta);fd=[a.fixed_delta_lo,a.fixed_delta_hi] if asm else quant(boot.fixed_delta)
        assert np.allclose([v.ref,v.matched,r.fixed,j.G,z.observed,r.mix+r.within],[d0,d1,g,g,r.mix,r.pooled]);assert np.isclose(pv,.8542 if asm else .592)
        rows.append([s,v.n,v.layers,int(v.eligible),int(v.hits),d0,d1,d1-d0,*dl,*fd,g,*joint,*fixed,j.lo,j.hi,pv,r.pooled,r.mix,z.lo,z.hi,r.within,r.null_mean,r.q025,r.q975,r.centered_p])
    q=pd.DataFrame(rows,columns='study n layers all_pairs matched_pairs D0 D1 delta delta_joint_lo delta_joint_hi delta_fixed_lo delta_fixed_hi G joint_lo joint_hi fixed_lo fixed_hi jack_lo jack_hi p pooled C C_lo C_hi L pooled_null_mean null_q025 null_q975 p_centered'.split());q.to_csv(D/'main.csv',index=False);print(q.T)
if __name__=='__main__':build()
