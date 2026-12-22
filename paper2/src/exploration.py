"""Post-score development only. All outcomes already seen, no new held-out panels."""
import warnings
import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from retrieval import norm,orders,scores
from jump_replay import table
from development import chemical,cosine,labels
from response import read

def gallery():
    d=pd.read_csv('private_split.csv',dtype=str)
    blocks=[];masks=[];ids=[]
    for i in [0,2,4]:
        t=pd.read_parquet(f'inputs/gallery{i}.parquet')
        t.columns=t.columns.str.removeprefix('Metadata_')
        keys=['Source','Plate','Well']
        s=d[d.plate_order==str(i)].merge(t,on=keys,validate='1:1')
        a=s[[k for k in t if k not in keys]].to_numpy(float)
        z,m=norm(a,a[s.vehicle=='True'])
        blocks.append(z[s.role=='gallery'])
        masks.append(m)
        ids.extend(s.JCP2022[s.role=='gallery'])
    ix=np.argsort(ids)
    x=np.vstack(blocks)[ix][:,np.logical_and.reduce(masks)]
    g=np.array(ids)[ix]
    c=table('compound.csv.gz').set_index('JCP2022').loc[g]
    return g,chemical(c)[1],cosine(x)

def edges(a):
    v=np.zeros_like(a)
    np.put_along_axis(v,orders(a)[:,:5],.2,axis=1)
    return v

def diffuse(query,ref):
    return .5*query+.5*edges(query)@ref

def chemical_graph():
    d=np.load('blind.npz')
    g,t,m=gallery()
    assert np.array_equal(g,d['gallery'])
    a,b=d['test_structure'],d['test_morphology']
    q=(a+b)/2
    k=(t+m)/2
    p=np.random.default_rng(42).permutation(len(g))
    # Two-hop query to neighbors to gallery. Second hop uses dense similarity weights.
    models={'direct':q,'typed':(diffuse(a,t)+diffuse(b,m))/2,'homogeneous':diffuse(q,k),
            'shuffle':diffuse(q,k[np.ix_(p,p)])}
    names=labels()
    v=names.loc[g].values
    y=names.loc[d['test']].values
    models['kernel_ridge']=q@np.linalg.solve(k+np.eye(len(g)),(v[:,None]==v).astype(float))
    rows=[]
    for name,z in models.items():
        s=scores(z,y,v)
        ret=np.isin(y,v)
        group=pd.Series(s[ret,0]).groupby(y[ret]).mean()
        rows.append([name,len(y),len(group),group.mean(),s[:,1].sum()])
    pd.DataFrame(rows,columns='model queries targets macro_AP hits'.split()).to_csv('diffusion.csv',index=False)

def mlp():
    d=np.load('panel.npz')
    x=d['x']
    rows=[]
    for j,ix in enumerate(d['rows']):
        y,_=read('train',ix[:96])
        t,_=read('test',ix[96:])
        keep=d['g'][None,:]!=d['ids'][96:,None]
        for seed in [42,43,44]:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                fit=MLPRegressor(hidden_layer_sizes=(8,),activation='tanh',solver='lbfgs',
                    max_iter=200,random_state=seed).fit(x[:96],y)
            z=fit.predict(x[96:])
            assert np.isfinite(z).all()
            for mode,mask in [('primary',keep),('omit_train_targets',keep&~np.isin(d['g'],d['ids'][:96]))]:
                def loss(a):return np.mean(np.sum(mask*(a-t)**2,1)/mask.sum(1))
                f=np.load('fit%d.npz'%j)
                rows.append([mode,seed,j,loss(z),loss(f['ridge']),loss(f['message']),
                    sum(issubclass(u.category,ConvergenceWarning) for u in w)])
    pd.DataFrame(rows,columns='scope seed context mlp ridge message warnings'.split()).groupby(
        ['scope','seed']).agg({'mlp':'mean','ridge':'mean','message':'mean','warnings':'sum'}).to_csv('mlp_stress.csv')
if __name__=='__main__':chemical_graph();mlp()
