"""Development only. Reuse one nonclinical apparatus and never expose the pool to a fit."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from pathlib import Path
import sys

def unrestricted(x,y,idx,query):
    f=StandardScaler().fit(x[idx])
    return Ridge().fit(f.transform(x[idx]),y[idx]).predict(f.transform(x[query]))

def gates(x,y,h):
    grid=np.arange(5)/4
    pred=[];tuning=[]
    for j in range(len(x)):
        tr=np.delete(np.arange(len(x)),j)
        q=np.vstack([unrestricted(x,y,tr[tr!=i],[i]) for i in tr])
        loss=[np.mean((q*(1-w+w*h[tr])-y[tr])**2) for w in grid]
        tuning.append(grid[np.argmin(loss)])
        pred.append(unrestricted(x,y,tr,[j])[0])
    return np.array(pred),np.array(tuning)

def trajectory(x,y,h,order,method,noise):
    observed,pool,test=np.split(order,[3,8])
    assert len(set(order))==len(order)==11
    steps=[];actions=[]
    for budget in range(5):
        u=x[observed]
        cov=np.linalg.inv(np.eye(u.shape[1])+u.T@u/noise)
        mu=x@cov@u.T@y[observed]/noise
        var=np.sum((x@cov)*x,axis=1)
        mse=np.mean((mu[test]-y[test])**2)
        steps.append([mse,mse-noise-var[test].mean()])
        if budget==4:break
        if method=='random':score=np.ones(len(pool))
        if method=='variance':score=var[pool]
        if method=='energy':score=var[pool]*np.mean(mu[pool]**2,axis=1)
        if method=='diversity':score=np.sum((x[pool,None]-u)**2,axis=2).min(1)
        if method=='disagreement':score=(h[pool]*(1-h[pool])*mu[pool]**2).mean(1)
        j=np.argmax(score)
        actions.append(pool[j])
        observed=np.r_[observed,pool[j]]
        pool=np.delete(pool,j)
    return np.array(steps),actions

def run(p,path):
    d=p/'reviews/20261222T202544Z'
    sys.path.insert(0,str(d))
    from light import read,describe,inputs,outputs
    ref,y=read(path)
    x,_=describe(ref)
    tab=pd.read_csv(d/'reachability.csv')
    assert tab.actuator.tolist()==list(np.repeat(inputs,4)) and tab.output.tolist()==outputs*11
    h=tab.path_fraction.values.reshape(y.shape)
    r,w=gates(x,y,h)
    cls=np.broadcast_to((np.arange(11)<5)[:,None],y.shape)
    masks=dict(ungated=np.ones_like(h),intersection=h==1,union=h>0,frequency=h,
        class_only=cls,soft=1-w[:,None]+w[:,None]*h,random=np.random.default_rng(42).permutation(cls))
    errors={name:np.mean((r*v-y)**2,axis=1) for name,v in masks.items()}
    assert np.array_equal(cls,h>0)
    assert np.array_equal(errors['class_only'],errors['union'])
    rows=[]
    for name,a in errors.items():
        delta=a-errors['ungated']
        rows.append([name,a.mean(),delta.mean(),delta.min(),delta.max(),(delta<0).sum(),(delta>0).sum(),
            (masks[name]!=1).sum()])
    pd.DataFrame(rows,columns='gate mse difference low high wins losses affected'.split()).to_csv('orientation_disagreement.csv',index=False)
    pd.Series(w).value_counts().sort_index().rename_axis('lambda').to_csv('soft_grid.csv',header=['folds'])
    z=np.c_[np.ones(len(x)),x]
    curves=[];risks=[]
    for noise in [1.,.1]:
        for method in ['random','variance','diversity','energy','disagreement']:
            stats=[];acts=[]
            for seed in range(42,142):
                order=np.random.default_rng(seed).permutation(11)
                step,act=trajectory(z,y,h,order,method,noise)
                stats.append(step);acts.append(act)
            values=np.array(stats)
            for i,(e,c) in enumerate(values.mean(0)):curves.append([noise,method,i,5-i,e,c])
            area=np.trapezoid(values[:,:,0],axis=1)/4
            if method=='random':base=area;baseline=np.array(acts)
            diff=area-base
            risks.append([noise,method,len(area),area.mean(),diff.mean(),*np.quantile(diff,[.025,.975]),
                (diff<0).sum(),np.all(baseline==acts,axis=1).sum()])
    pd.DataFrame(curves,columns='variance method cost remaining mse calibration_gap'.split()).to_csv('acquisition_curves.csv',index=False)
    pd.DataFrame(risks,columns='variance method splits area minus_random p025 p975 wins same_sequence'.split()).to_csv('policy_risk.csv',index=False)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
