import io,gzip,zipfile,struct,numpy as np,pandas as pd
# Limited reader for the vector data frames in Zenodo 6497286. Never execute archived R code.
def frame(name):
    z=zipfile.ZipFile('ASM.zip'); f=io.BytesIO(gzip.decompress(z.read('ASM_Adversity/data/'+name+'.Rdata')));refs=[]
    def num():return struct.unpack('>i',f.read(4))[0]
    assert f.read(7)==b'RDX3\nX\n'; f.read(12);f.read(num())
    def read():
        flags=num();t=flags&255
        if t==254:return {}
        if t==255:return refs[(flags>>8)-1]
        if t==1:
            s=read();refs.append(s);return s
        if t==2:
            assert flags&1024; key=read();value=read();return {key:value,**read()}
        if t==9:
            n=num();return f.read(n).decode('latin1') if n>=0 else None
        if t in [13,14,10]:
            n=num();w=8 if t==14 else 4; x=np.frombuffer(f.read(n*w),dtype='>f8' if w==8 else '>i4').astype(float);x[x==-2147483648]=np.nan
        elif t in [16,19]:x=[read() for _ in range(num())]
        else:raise ValueError(t,f.tell())
        if flags&512:
            attr=read()
            if 'levels' in attr:x=[attr['levels'][int(i)-1] if np.isfinite(i) else None for i in x]
            if t==19:return pd.DataFrame(dict(zip(attr['names'],x)))
        return x
    out=next(iter(read().values()));assert not f.read();return out
if __name__=='__main__':
    a=frame('df_rat').query('project=="3Z02"').copy(); b=frame('SCR_clear').query('project=="3Z02"').copy()
    a['Subject']='3Z02_HH_'+a.ID.str.zfill(3)
    assert (a.path.str.extract(r'3Z02HH(\d+)[_/]',expand=False)==a.ID.str.zfill(3)).all()
    a['Stimulus']='StimOnset_'+a.picture.str.removesuffix('.jpg');a['R']=a.arousal_rating.astype(int)
    keys=['Subject','Stimulus']; assert not a.duplicated(keys).any()
    assert not b.duplicated(keys+['NumberOfTimePresented']).any()
    d=b.pivot(index=keys,columns='NumberOfTimePresented',values='amplitudes').reset_index().merge(a[keys+['R']],on=keys,validate='1:1')
    print(len(a),len(b),len(d),d.Subject.nunique(),d.Stimulus.nunique());d=d.dropna().copy();print(len(d),d.Subject.nunique());d['Y']=(d[1]+d[2])/2
    d=d[~d.Stimulus.str.contains('Ero')].copy();assert (d[[1,2]]>=0).all().all()
    print('restricted',len(d),d.Subject.nunique());g=d.groupby(['Stimulus','R']);n=g.size();print(len(n),sum(n>=10),sum(n>=20),n.median(),n[n>=10].sum());print(n.unstack().ge(10).sum());print('zeros', (d.Y==0).mean())
    for col in [1,2]:
        d['resp']=(d[col]>0).astype(int);s=g.resp.sum();rate=2*s*(n-s)/(n*(n-1));ok=n>=10
        base=d.groupby('Stimulus').resp.agg(['size','sum']);p=2*base['sum']*(base['size']-base['sum'])/(base['size']*(base['size']-1))
        matched=rate[ok].groupby(level=0).mean();print('discordance',col,matched.mean(),p.mean(),len(matched),d.resp.mean());assert len(matched)==24
        for cut in [2,10,20]:
            use=n>=cut; total=lambda v:v[use].groupby(level=0).sum()
            pair=total(2*s*(n-s))/total(n*(n-1)); print('pair-weight',cut,pair.mean(),p.loc[pair.index].mean(),len(pair))
        by=d.pivot(index='Subject',columns='Stimulus',values='resp').to_numpy(); x,y=np.triu_indices(190,1)
        ratings=d.pivot(index='Subject',columns='Stimulus',values='R').to_numpy(); eq=ratings[x]==ratings[y]; diff=by[x]!=by[y]
        assert np.allclose(diff.mean(axis=0),p.values) and np.allclose((diff*eq).sum(axis=0)/eq.sum(axis=0), (2*s*(n-s)).groupby(level=0).sum()/(n*(n-1)).groupby(level=0).sum())
    print('repeat discordance',((d[1]>0)!=(d[2]>0)).mean())
    def gap(x):
        y=x.to_numpy();return np.abs(y[:,None]-y)[np.triu_indices(len(y),1)].mean()
    for col in [1,2,'Y']:
        same=g[col].apply(gap) if n.min()>1 else d[d.groupby(['Stimulus','R']).R.transform('size')>=10].groupby(['Stimulus','R'])[col].apply(gap)
        same=same[n>=10];base=d.groupby('Stimulus')[col].apply(gap);ss=same.groupby(level=0).mean(); print(col,len(ss),ss.mean(),base.loc[ss.index].mean(),(ss/base.loc[ss.index]).mean())
    print('repeat gap',(d[1]-d[2]).abs().mean());print('means',d[[1,2]].mean())
