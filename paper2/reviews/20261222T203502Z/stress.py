"""Secondary intensity extrapolation. Same hardware and reused reference arms."""
import sys,zipfile,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import autograd.numpy as a
from autograd import grad
from autograd.misc.optimizers import adam
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from light import read,inputs,outputs,describe,masks
from uncertainty import reach

def gaussian(x,y,t,seed,chain):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.2,(x.shape[1],3)),np.zeros(3),np.full(3,-2.),
            rng.normal(0,.2,(3,4)),np.zeros(4)]
    w=np.array([[0,.7,0],[0,0,-.5],[0,0,0]])*int(chain)
    transform=np.eye(3)+w+w@w
    def loss(p,step):
        mean=a.dot(x,p[0])+p[1]
        var=a.exp(2*p[2])
        decoder=a.dot(transform,p[3])
        err=a.dot(mean,decoder)+p[4]-y
        kl=.5*a.mean(mean**2+var-1-2*p[2])
        return a.mean(err**2)+a.mean(a.dot(var,decoder**2))+.001*kl
    p=adam(grad(loss),params,num_iters=200,step_size=.02)
    assert np.isfinite(loss(p,200))
    return (t@p[0]+p[1])@transform@p[3]+p[4]

def evaluate(ref,mid):
    x,c=describe(ref)
    test=x[:5].copy()
    test[:,0]=np.repeat([171.,80.5],[3,2])/ref.std(0)[:5]
    test[:,-4:]=test[:,0,None]*c[:5]
    gate=masks(c,.05)['intersection']
    preds=[]
    for i in range(5):
        tr=np.arange(11)!=i
        scale=StandardScaler().fit(x[tr])
        u,v=scale.transform(x[tr]),mid[tr]
        t=scale.transform(test[[i]])
        pc=PCA(3,svd_solver='full').fit(u)
        ridge=Ridge(1).fit(u,v).predict(t)
        paths,_=reach(ref[:,[i,11,12,13,14]],81+i)
        mlp=MLPRegressor(hidden_layer_sizes=(8,),activation='tanh',solver='lbfgs',random_state=81,max_iter=2000)
        row=dict(mean=v.mean(0,keepdims=True),zero=np.zeros_like(ridge),ridge=ridge,
                 gated=ridge*gate[i],pcr=Ridge(1).fit(pc.transform(u),v).predict(pc.transform(t)),
                 mlp=mlp.fit(u,v).predict(t),necessary=ridge*paths.min(0),
                 possible=ridge*paths.max(0),frequency=ridge*paths.mean(0))
        # Independently verify primary prediction with the dual normal equations.
        dual=v.mean(0)+t@u.T@np.linalg.solve(u@u.T+np.eye(10),v-v.mean(0))
        np.testing.assert_allclose(ridge,dual,atol=1e-10)
        for name in ['chain','free']:
            row[name]=np.concatenate([gaussian(u,v,t,s,name=='chain') for s in range(230,233)])
            row[name+'_gated']=row[name]*gate[i]
        preds.append(row)
    return {key:np.stack([row[key] for row in preds]) for key in preds[0]}

def main(path):
    ref,mid=read(path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        forecasts={name:evaluate(block,mid) for name,block in [('full',ref),('early',ref[:2250]),('late',ref[2250:])]}
    assert not w
    with zipfile.ZipFile(path) as z:
        def frame(s):
            with z.open('lt_interventions_standard_v1/uniform_'+s+'.csv') as f:return pd.read_csv(f)
        raw=frame('reference')
        times=[raw.timestamp]+[frame(k+'_mid').timestamp for k in inputs]
        y=[]
        for i,key in enumerate(inputs[:5]):
            df=frame(key+'_strong')
            assert len(df)==1000
            times.append(df.timestamp)
            cmd=df[key].to_numpy()
            if i>=3:
                assert np.max(abs(cmd-cmd.round()))<.06
                cmd=cmd.round()
            assert set(cmd)==set(range(171,256) if i<3 else range(66,106))
            control=raw[outputs].iloc[4500+i*500:5000+i*500]
            y.append((df[outputs].mean()-control.mean())/ref.std(0)[-4:])
        assert len(np.unique(np.concatenate(times)))==26000
    y=np.array(y)
    rows=[]
    for name,pred in forecasts.items():
        losses={k:np.mean((v-y[:,None,:])**2,axis=(1,2)) for k,v in pred.items()}
        for k,v in losses.items():
            assert np.isfinite(v).all() and len(v)==5
            diff=v-losses['ridge']
            rows.append((name,k,v.mean(),diff.mean(),diff.min(),diff.max(),(diff<0).sum(),(diff>0).sum()))
    table=pd.DataFrame(rows,columns='window method mse difference low high wins losses'.split())
    print(table.to_csv(index=False,float_format='%.10g'),end='')
if __name__=='__main__':main(Path(sys.argv[1]))
