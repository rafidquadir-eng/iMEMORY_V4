"""Oracle simulation only. Pair masking and conditional response prediction."""
import argparse,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

def one_view(model,available):
    return model.predict(available)

def fit(x,y,seed,activation):
    net=MLPRegressor(hidden_layer_sizes=(6,),activation=activation,solver='adam',
                     max_iter=250,alpha=.001,random_state=seed)
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter('always',ConvergenceWarning)
        net.fit(x,y)
    return net,len(events)

def simulate(seed):
    rng=np.random.default_rng(seed)
    # Two nonlinear views share two coordinates and carry two private ones each.
    u=rng.normal(size=(768,6))
    x=u[:,[0,1,2,3]]@rng.normal(size=(4,8))
    y=u[:,[0,1,4,5]]@rng.normal(size=(4,8))
    y=np.tanh(y)+rng.normal(size=y.shape)*.05
    train=slice(512)
    test=slice(512,None)
    permutation=rng.permutation(512)
    records=[]
    def evaluate(task,a,b,actual,model,truth):
        for kind in ['identity','tanh']:
            f,count=fit(a,b,seed,kind)
            guess=one_view(f,actual)
            assert np.isfinite(guess).all()
            records.append([task,model,kind,((guess-truth)**2).mean(),count,f.n_iter_,sum(c.size for c in f.coefs_+f.intercepts_)])
    for name,ix in [('paired',train),('shuffled',permutation)]:
        evaluate('translation',x[train],y[ix],x[test],name,y[test])
    evaluate('reconstruction',x[train],x[train],x[test],'same_view',x[test])
    # A known linear chain shifts downstream means under an exogenous input.
    # The diagnostic observes assigned shifts only. No response feeds the encoder.
    a=rng.normal(size=(768,4))
    b=np.diag([.6,.6,.6],1)
    h=a@np.linalg.inv(np.eye(4)-b)
    z=h@rng.normal(size=(4,8))
    z=np.sin(z)+rng.normal(size=z.shape)*.1
    for name,desc in [('correct',h),('own',a),('reversed',a@np.linalg.inv(np.eye(4)-b.T))]:
        evaluate('shift',desc[train],z[train],desc[test],name,z[test])
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    d=pd.DataFrame([v for seed in [42,137,271] for v in simulate(seed)],
                   columns='task input activation mse warnings iterations parameters'.split())
    by=d.groupby(['task','input','activation'])
    by.agg(mean=('mse','mean'),worst=('mse','max'),best=('mse','min'),warnings=('warnings','sum'),
           parameters=('parameters','first'),iterations=('iterations','mean')).to_csv(args.out,mode='x')
