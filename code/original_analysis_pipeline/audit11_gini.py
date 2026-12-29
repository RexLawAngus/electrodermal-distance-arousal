"""Categorical empirical Gini ratio; diagnostic of diagonal bias, no new tests."""
from audit11 import *

def main():
    name,R,Y,f,tol=next(designs());rows=[];n=R.shape[1]
    for k,u in enumerate(R):
        d=abs(Y[:,k,:,None]-Y[:,k,None,:]).mean(0);base=d.mean();hit=u[:,None]==u;size=hit.sum(1);group=((hit*d).sum(1)/size).mean();m=len(np.unique(u))
        # Under random permutation, off-diagonal distances average n*base/(n-1).
        null=base*(n-m)/(n-1);assert np.isclose(null,((size-1)/size).mean()*d.sum()/n/(n-1))
        rows.append([k,m,base,group,null,100*(1-group/base),100*(1-null/base)])
    q=pd.DataFrame(rows,columns='layer groups base group null plugin null_plugin'.split());q.to_csv(out/'11_gini.csv',index=False);print(100*(1-q[['group','null']].mean()/q.base.mean()))
if __name__=='__main__':main()
