"""Sensitivity calculation under assumed normal paired differences and moderate imbalance."""
import numpy as np
import pandas as pd
from scipy.stats import t
def simulate():
    rows=[]
    rng=np.random.default_rng(42)
    for task,margin,sd in [('AP',.02,.15),('relative_mse',.05,.25)]:
        for n in [10,20,32,50,100,250,500,1000]:
            m=max(3,int(.8*n))
            diff=rng.normal(margin,sd,(2000,m))
            half=t.ppf(.975,m-1)*diff.std(1,ddof=1)/np.sqrt(m)
            rows.append([task,margin,sd,n,m,half.mean(),(diff.mean(1)>half).mean()])
    pd.DataFrame(rows,columns='task margin assumed_sd groups effective half_width positive_detection'.split()).to_csv('design.csv',index=False)
if __name__=='__main__':simulate()
