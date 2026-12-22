"""Nonclinical identity holdout on the Causal Chamber light tunnel.
Gamella, Peters and Buehlmann (2025), doi:10.1038/s42256-024-00964-x.
Derived statistics from CC BY 4.0 CSVs. No raw rows or predictions exported.
"""
import hashlib,sys,zipfile,warnings,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sha='8781960b5fff5d752f57566393d4b0f8706cac9b2cd2a3d3226442f17c7bab60'
inputs='red green blue pol_1 pol_2 l_11 l_12 l_21 l_22 l_31 l_32'.split()
outputs='current vis_1 vis_2 vis_3'.split()
def read(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    with zipfile.ZipFile(path) as z:
        def load(name,n):
            with z.open('lt_interventions_standard_v1/uniform_'+name+'.csv') as f:
                d=pd.read_csv(f)
            assert len(d)==n and d.timestamp.is_unique
            a=d[inputs+outputs].to_numpy(float)
            assert np.isfinite(a).all()
            return a,d.timestamp.to_numpy()
        ref,t=load('reference',10000)
        times=[t]
        assert np.unique(ref,axis=0).shape[0]==10000
        controls=ref[4500:,-4:].reshape(11,500,4)
        responses=[]
        for i,key in enumerate(inputs):
            a,u=load(key+'_mid',1000)
            times.append(u)
            lo,hi=(86,170) if i<3 else (26,65) if i<5 else (171,255)
            # Recorded angle commands cluster around whole degrees. Check
            # support after decoding, never round features or responses.
            cmd=a[:,i].copy()
            if key.startswith('pol_'):
                assert np.max(abs(cmd-cmd.round()))<.06
                cmd=cmd.round()
            assert set(cmd)==set(range(lo,hi+1))
            responses.append(a[:,-4:].mean(0)-controls[i].mean(0))
        assert len(np.unique(np.concatenate(times)))==21000
        return ref[:4500],np.array(responses)/ref[:4500,-4:].std(0)

def masks(corr,t):
    # Independent roots, no leaf edges. Two or more parents fix all
    # incident arrows by unshielded colliders. A single edge is reversible.
    union=(abs(corr)>=t).astype(float)
    need=union*(union.sum(0)>=2)
    freq=(union+need)/2
    avg=[];selected=union.copy()
    for j in range(corr.shape[1]):
        paths=[union[:,j]]
        if union[:,j].sum()==1:
            paths.append(need[:,j])
            if j%2:selected[:,j]=need[:,j]
        avg.append(np.mean(paths,axis=0))
    np.testing.assert_array_equal(freq,np.array(avg).T)
    return dict(intersection=need,union=union,frequency=freq,selected=selected)

def describe(ref):
    c=np.corrcoef(ref.T)[:11,11:]
    delta=np.repeat([86.,40.5,128.],[3,2,6])/ref.std(0)[:11]
    types=np.eye(3)[np.repeat(np.arange(3),[3,2,6])]
    return np.c_[delta,types,c,c*delta[:,None]],c

def predict(x,y):
    all_pred={k:[] for k in ('ridge','mean','pcr','mlp','shuffle')}
    fails=0
    for i in range(len(x)):
        tr=np.arange(len(x))!=i
        assert tr.sum()==10
        scale=StandardScaler().fit(x[tr])
        a,b=scale.transform(x[tr]),scale.transform(x[[i]])
        v=y[tr]
        fit=lambda u,w,z:Ridge(alpha=1).fit(u,w).predict(z)[0]
        pc=PCA(n_components=3,svd_solver='full').fit(a)
        all_pred['pcr'].append(fit(pc.transform(a),v,pc.transform(b)))
        all_pred['ridge'].append(fit(a,v,b))
        all_pred['mean'].append(v.mean(0))
        all_pred['shuffle'].append(fit(a,np.random.default_rng(81+i).permutation(v),b))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            mlp=MLPRegressor(hidden_layer_sizes=(8,),activation='tanh',solver='lbfgs',random_state=81,max_iter=2000)
            all_pred['mlp'].append(mlp.fit(a,v).predict(b)[0])
            fails+=sum(issubclass(r.category,ConvergenceWarning) for r in w)
    return {k:np.array(v) for k,v in all_pred.items()},fails

def run(path,out):
    ref,y=read(path)
    x,c=describe(ref)
    pred,fails=predict(x,y)
    r=pred['ridge']
    rng=np.random.default_rng(81)
    boot=np.array([describe(ref[rng.integers(len(ref),size=len(ref))])[1] for _ in range(100)])
    edges=[];graphs={}
    for threshold in [.05,.03,.10]:
        m=masks(c,threshold)
        graphs[str(threshold)]={'per_sensor_DAG_counts':[2 if n==1 else 1 for n in m['union'].sum(0)],
            'necessary_paths':int(m['intersection'].sum()),'possible_paths':int(m['union'].sum())}
        for name,mask in m.items():pred[name+str(threshold)]=mask*r
        for j,key in enumerate(outputs):
            for i,source in enumerate(inputs):
                edges.append([threshold,source,key,m['frequency'][i,j],(abs(boot[:,i,j])>=threshold).mean()])
    needed=masks(c,.05)['intersection']
    pred.update(zero=np.zeros_like(y),open=r.copy(),random=r*rng.permutation(needed))
    assert np.array_equal(pred['open'],r)
    base=((r-y)**2).mean(1)
    rows=[];paired=[];parts=[]
    for k,p in pred.items():
        assert p.shape==y.shape and np.isfinite(p).all()
        err=(p-y)**2
        v=err.mean(1)
        def cosine(a,b):
            den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
            good=den>0
            return (((a*b).sum(1)[good]/den[good]).mean() if good.any() else np.nan,int(good.sum()))
        top=np.argmax(abs(y),axis=1)
        signed=(np.argmax(abs(p),axis=1)==top)&((p*y)[np.arange(len(y)),top]>0)
        rows.append([k,len(y),v.mean(),1-v.mean()/np.mean(y*y),*cosine(p,y),
                     *cosine(p-p.mean(1,keepdims=True),y-y.mean(1,keepdims=True)),signed.mean(),(p-y).mean()])
        paired.append([k,(v-base).mean(),(v-base).min(),(v-base).max(),int((v<base).sum()),int((v>base).sum())])
        for flag in [0,1]:
            z=err[needed==flag]
            parts.append([k,flag,len(z),z.mean() if z.size else np.nan])
    out.mkdir(mode=0o700)
    def write(name,rows,cols):
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/(name+'.csv'),index=False,float_format='%.10g',na_rep='NA')
    write('orientation_evidence',edges,'threshold actuator output path_fraction bootstrap_selection')
    write('ood_metrics',rows,'method identities mse r2_vs_zero cosine n_cos pearson n_cor signed_top1 bias')
    write('paired_effects',paired,'method minus_ridge min max wins losses')
    write('ablation',parts,'method retained_under_primary cells mse')
    (out/'essential_graph.json').write_text(json.dumps(graphs,indent=2)+'\n')
    (out/'failure_counts.csv').write_text('attempted_folds,mlp_convergence_warnings,failed_folds\n11,%s,0\n'%fails)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
