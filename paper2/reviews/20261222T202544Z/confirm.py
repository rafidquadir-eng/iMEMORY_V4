"""Independent primary recomputation with dual ridge and Cholesky whitening."""
import sys,zipfile
from pathlib import Path
import pandas as pd
import numpy as np
import light

def physical(path):
    # Recompute target blocks and inputs without using the fitted estimator.
    with zipfile.ZipFile(path) as z:
        def tab(s):
            with z.open('lt_interventions_standard_v1/uniform_'+s+'.csv') as f:return pd.read_csv(f)
        base=tab('reference')
        c=base.iloc[:4500]
        out=light.outputs
        scale=c[out].std(ddof=0)
        y=[];x=[];m=[]
        for i,name in enumerate(light.inputs):
            v=tab(name+'_mid')[out].mean()
            ctrl=base.iloc[4500+500*i:5000+500*i][out].mean()
            y.append((v-ctrl)/scale)
            corr=c[out].corrwith(c[name]).to_numpy()
            shift=[86,40.5,128][int(i>=3)+int(i>=5)]/c[name].std(ddof=0)
            x.append([shift,i<3,3<=i<5,i>=5,*corr,*(corr*shift)])
            m.append(abs(corr)>=.05)
    x,y,m=map(np.array,(x,y,m))
    assert (m.sum(0)>1).all()
    reg=[];gate=[]
    for i in range(11):
        u=np.delete(x,i,0);v=np.delete(y,i,0)
        z=(x[i]-u.mean(0))/u.std(0)
        w=(u-u.mean(0))/u.std(0)
        pred=v.mean(0)+z@w.T@np.linalg.solve(w@w.T+np.eye(10),v-v.mean(0))
        reg.append((pred-y[i])**2)
        gate.append((m[i]*pred-y[i])**2)
    return np.mean(reg),np.mean(gate)

def paired(src):
    x,y,d,g=[pd.read_csv(src/(key+'.csv')).values for key in ['gene','lipid','diet','genotype']]
    d=d.flatten();g=g.flatten()
    result=[]
    for k,diet in enumerate(np.unique(d)):
        tr=np.flatnonzero(d!=diet);te=np.flatnonzero(d==diet)
        r=np.random.default_rng(909+k)
        r.permutation(32)
        swap=tr.copy()
        for level in sorted(set(zip(d[tr],g[tr]))):
            group=np.flatnonzero((d[tr]==level[0])&(g[tr]==level[1]))
            p=r.permutation(group)
            swap[p]=tr[np.roll(p,1)]
        assert not (tr==swap).any()
        X,Y=[(v-v[tr].mean(0))/v[tr].std(0) for v in (x,y)]
        def L(a):return np.linalg.cholesky(a.T@a/32+.1*np.eye(a.shape[1]))
        a=X[tr]
        left=np.linalg.inv(L(a))
        errors=[]
        for idx in (tr,swap):
            b=Y[idx]
            u=np.linalg.svd(left@a.T@b@np.linalg.inv(L(b).T),full_matrices=False)[0][:,:3]
            h=X@left.T@u
            pred=h[te]@h[tr].T@np.linalg.solve(h[tr]@h[tr].T+np.eye(32),b)
            errors.append(np.mean(((pred-Y[te])*y[tr].std(0))**2))
        result.append(errors)
    return np.mean(result,0)

if __name__=='__main__':
    p=Path(__file__).parent
    v=pd.read_csv(p/'ood_metrics.csv').set_index('method')
    w=pd.read_csv(p/'view_metrics.csv').set_index(['direction','model','pairs'])
    np.testing.assert_allclose(physical(Path(sys.argv[1])),v.loc[['ridge','intersection0.05'],'mse'],atol=1e-8)
    np.testing.assert_allclose(paired(Path(sys.argv[2])),[w.loc['gene_lipid','rcca',j].mse for j in ('true','within')],atol=1e-7)
    print('Independent physical and mouse contrasts passed')
