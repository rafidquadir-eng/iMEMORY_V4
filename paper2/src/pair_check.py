"""Post hoc paired controls. Preserve paired training groups across overlapping folds."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def run(p,src):
    d=p/'reviews/20261222T202544Z'
    sys.path[:0]=[str(d),str(p/'reviews/20261222T202835Z')]
    import paired as pa,inductive as ind
    for row in (d/'mouse.sha256').read_text().splitlines():
        h,name=row.split()
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==h
    read=lambda k:pd.read_csv(src/(k+'.csv')).values
    gene,lipid=read('gene'),read('lipid')
    diet,geno=[read(k).ravel() for k in ('diet','genotype')]
    groups=np.unique(np.c_[diet.astype(str),geno.astype(str)],axis=0,return_inverse=True)[1]
    rng=np.random.default_rng(42)
    draws=np.tile(np.arange(40),(2001,1))
    for group in np.unique(groups):
        ix=np.flatnonzero(groups==group)
        assert len(ix)==4
        draws[1:,ix]=rng.permuted(draws[1:,ix],axis=1)
    assert np.all(groups[draws]==groups)
    nulls=[];effects=[]
    for direction,x,y in [('gene_lipid',gene,lipid),('lipid_gene',lipid,gene)]:
        losses=[]
        for j,level in enumerate(np.unique(diet)):
            tr=diet!=level
            def standard(z):return (z-z[tr].mean(0))/z[tr].std(0)
            u,v=standard(x),standard(y)
            a=u[tr]
            wx,wy=pa.white(a),pa.white(v[tr])
            pred=[]
            for ij in draws[:,tr]:
                b=v[ij]
                cross=wx@(a.T@b/len(a))@wy
                z=wx@np.linalg.svd(cross,full_matrices=False)[0][:,:3]
                pred.append((u[~tr]@z@pa.ridge(a@z,b))*y[tr].std(0)+y[tr].mean(0))
            losses.append(np.mean((np.array(pred)-y[~tr])**2,axis=(1,2)))
            adj=ind.graph(a)
            for k,g in [('typed',adj),('rewired_summary',ind.rewire(adj,110+j))]:
                f=ind.features(u,g,'typed')
                model=Ridge().fit(f[tr],v[tr])
                estimate=model.predict(f[~tr])*y[tr].std(0)+y[tr].mean(0)
                effects.append([direction,j,k,np.mean((estimate-y[~tr])**2)])
        loss=np.mean(losses,0)
        assert np.isfinite(loss).all()
        nulls.append([direction,loss[0],loss[1:].mean(),*np.quantile(loss[1:],[.025,.975]),
                      (1+np.sum(loss[1:]<=loss[0]))/2001])
    pd.DataFrame(nulls,columns='direction observed permuted low high lower_tail'.split()).to_csv('pairing_nulls.csv',index=False)
    pd.DataFrame(effects,columns='direction fold method mse'.split()).groupby(['direction','method']).mean()[['mse']].to_csv('summary_rewire.csv')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
