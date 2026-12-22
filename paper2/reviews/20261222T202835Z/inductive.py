"""Exploratory mouse development analysis on the previously scored folds.

Each observation uses one feature node per measured gene. A shared training
graph carries signed messages to expression nodes and an additional assay
summary node in the typed variant. No pretrained or historical parameters.
"""
import hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
from sklearn.exceptions import ConvergenceWarning

def graph(x):
    c=x.T@x/len(x)
    np.fill_diagonal(c,0)
    # Four nearest absolute correlations, then symmetric union.
    a=np.zeros_like(c)
    np.put_along_axis(a,np.argsort(-abs(c),kind='stable')[:,:4],1,axis=1)
    return np.maximum(a,a.T)*np.sign(c)

def rewire(a,seed):
    r=np.random.default_rng(seed)
    b=a.copy()
    ij=np.argwhere(np.triu(b)!=0)
    for _ in range(10*len(ij)):
        s,t=r.choice(len(ij),2,replace=False)
        i,j=ij[s];k,l=ij[t]
        if len({i,j,k,l})!=4 or b[i,l] or b[k,j] or b[i,j]!=b[k,l]:continue
        b[i,l]=b[l,i]=b[k,j]=b[j,k]=b[i,j]
        b[i,j]=b[j,i]=b[k,l]=b[l,k]=0
        ij[s]=i,l
        ij[t]=k,j
    assert not np.array_equal(a,b)
    for sign in [-1,1]:np.testing.assert_array_equal((a==sign).sum(0),(b==sign).sum(0))
    return b

def features(x,a,kind):
    if kind=='raw':return x
    z=x@a/abs(a).sum(0).clip(1)
    if kind=='typed':
        # Summary receives the mean over this assay, then broadcasts to genes.
        z=z+x.mean(1,keepdims=True)
    if kind=='none':z=np.zeros_like(x)
    return np.c_[x,np.tanh(x+z)]

def run(src,manifest):
    for row in manifest.read_text().splitlines():
        h,name=row.split()
        assert hashlib.sha256((src/name).read_bytes()).hexdigest()==h
    read=lambda k:pd.read_csv(src/(k+'.csv')).values
    x,y,d=read('gene'),read('lipid'),read('diet').ravel()
    assert np.isfinite(x).all() and np.isfinite(y).all() and len(np.unique(d))==5
    rows=[]
    for fold,diet in enumerate(np.unique(d)):
        tr=d!=diet;te=~tr
        assert tr.sum()==32 and te.sum()==8
        a=StandardScaler().fit(x[tr]);b=StandardScaler().fit(y[tr])
        u=a.transform(x);v=b.transform(y[tr])
        adj=graph(u[tr]);rand=rewire(adj,110+fold)
        copy=x.copy();copy[te]+=1e5
        np.testing.assert_array_equal(graph(StandardScaler().fit_transform(copy[tr])),adj)
        p=np.random.default_rng(81).permutation(x.shape[1])
        loss={}
        for name in ['raw','pca','mlp','none','homogeneous','typed','rewired']:
            model=Ridge(alpha=1)
            if name in ['pca','mlp']:
                f=u
                if name=='pca':f=PCA(3,svd_solver='full').fit(u[tr]).transform(u)
                else:model=MLPRegressor(hidden_layer_sizes=(8,),activation='tanh',solver='lbfgs',random_state=81,max_iter=2000)
            else:
                m=rand if name=='rewired' else adj
                f=features(u,m,name)
                if name!='raw':
                    pm=m[np.ix_(p,p)]
                    np.testing.assert_allclose(features(u[:,p],pm,name),f[:,np.r_[p,p+len(p)]],atol=1e-12)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                pred=b.inverse_transform(model.fit(f[tr],v).predict(f[te]))
            loss[name]=np.mean((pred-y[te])**2)
            assert np.isfinite(loss[name])
            rows.append([fold,name,f.shape[1],loss[name],loss[name]-loss['raw'],sum(issubclass(j.category,ConvergenceWarning) for j in w)])
    t=pd.DataFrame(rows,columns='fold model width mse delta warnings'.split())
    print(t.groupby('model').agg(folds=('fold','size'),width=('width','first'),mse=('mse','mean'),
        minus_raw=('delta','mean'),lo=('delta','min'),hi=('delta','max'),warnings=('warnings','sum')).to_csv(float_format='%.10g'),end='')

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
