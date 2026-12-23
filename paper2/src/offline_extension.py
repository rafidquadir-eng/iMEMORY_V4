"""Exhaustive Causal Chamber replay on recorded observations, unit costs only."""
import argparse,itertools as it,sys
from pathlib import Path
import numpy as np
import pandas as pd

def subsets(start,pool,budget):
    if set(start)&set(pool) or len(set(pool))!=len(pool) or not 0<=budget<len(pool):raise ValueError('support')
    return [start+extra for extra in it.combinations(pool,budget)]

def run(root,path,out):
    folder=root/'reviews/20261222T202544Z'
    sys.path.insert(0,str(folder))
    from light import read,describe
    a,y=read(path)
    x=np.c_[np.ones(len(y)),describe(a)[0]]
    h=pd.read_csv(folder/'reachability.csv').path_fraction.values.reshape(11,4)
    whole=set(range(11))
    families=np.repeat([0,1,2],[3,2,6])
    scenarios=[]
    for initial in it.combinations(range(11),3):
        for pool in it.combinations(sorted(whole-set(initial)),5):
            scenarios.append((initial,pool,tuple(sorted(whole-set(initial)-set(pool)))))
    assert len(scenarios)==9240
    mask=lambda t:sum(1<<i for i in t)
    init=np.array([mask(i) for i,p,t in scenarios])
    pool=np.array([p for i,p,t in scenarios])
    test=np.array([t for i,p,t in scenarios])
    rows=[];risks=[];agree=[]
    weights=np.array([1,2,2,2,1])/8
    for noise in [1.,.1]:
        error=np.zeros((2048,11));gap=error.copy()
        scores={k:error.copy() for k in ['variance','diversity','class','energy','disagreement']}
        for n in range(3,8):
            for tr in it.combinations(range(11),n):
                idx=list(tr);m=mask(tr)
                u=x[idx]
                cov=np.linalg.inv(np.eye(u.shape[1])+u.T@u/noise)
                mu=x@cov@u.T@y[idx]/noise
                var=np.sum((x@cov)*x,axis=1)
                error[m]=np.mean((mu-y)**2,axis=1)
                gap[m]=error[m]-noise-var
                scores['variance'][m]=var
                scores['diversity'][m]=((x[:,None]-u)**2).sum(2).min(1)
                scores['class'][m]=-np.bincount(families[idx],minlength=3)[families]
                scores['energy'][m]=var*np.mean(mu**2,axis=1)
                scores['disagreement'][m]=(h*(1-h)*mu**2).mean(1)
        values={};actions={}
        for name in ['random',*scores]:
            m=init.copy()
            available=np.ones_like(pool,dtype=bool)
            losses=[];act=[]
            for b in range(5):
                if name=='random':
                    masks=np.array([[mask(j) for j in subsets(i,p,b)] for i,p,t in scenarios])
                else:masks=m[:,None]
                loss=error[masks[:,:,None],test[:,None,:]].mean((1,2))
                residual=gap[masks[:,:,None],test[:,None,:]].mean()
                losses.append(loss)
                ties=0
                if name!='random' and b<4:
                    s=np.where(available,scores[name][m[:,None],pool],-np.inf)
                    ties=((s==s.max(1)[:,None]).sum(1)>1).sum()
                    best=s.argmax(1)
                    pick=pool[np.arange(len(m)),best]
                    act.append(pick)
                    available[np.arange(len(m)),best]=False
                    m+=1<<pick
                rows.append([noise,name,b,loss.mean(),residual,ties])
            area=weights@np.array(losses)
            values[name]=area
            if act:actions[name]=np.array(act)
            delta=area-values['random']
            strata=pd.Series(delta).groupby(init).mean()
            risks.append([noise,name,len(delta),area.mean(),delta.mean(),(delta<0).sum(),strata.min(),strata.max()])
        for k in actions:
            agree.append([noise,k,(actions[k][0]==actions['variance'][0]).mean(),(actions[k]==actions['variance']).all(0).mean(),
                np.mean(values[k]-values['variance'])])
    out.mkdir()
    for name,v,cols in [('acquisition_curves',rows,'noise method cost mse calibration_gap decision_ties'),
        ('policy_risk',risks,'noise method partitions area delta wins min_initial max_initial'),
        ('policy_disagreements',agree,'noise method first_agree sequence_agree minus_variance')]:
        pd.DataFrame(v,columns=cols.split()).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['paper2','archive','out']:p.add_argument(k,type=Path)
    run(*vars(p.parse_args()).values())
