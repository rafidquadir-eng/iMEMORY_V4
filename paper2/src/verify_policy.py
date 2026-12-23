"""Reconstruct the two leading deterministic policies and the random mean independently."""
from pathlib import Path
import argparse,hashlib,zipfile
import numpy as np
import pandas as pd

def verify(src,folder):
    with zipfile.ZipFile(src) as z:
        def raw(label):
            entry,=[k for k in z.namelist() if k.endswith('/'+label+'.csv')]
            with z.open(entry) as f:
                return pd.read_csv(f,usecols=['load_out','flag','pressure_upwind','pressure_downwind'])
        off=raw('fans_off')
        all_obs=raw('random_loads_both')
    assert np.array_equal(all_obs.flag.values,np.repeat(np.arange(2000),100))
    levels=np.rint(100*all_obs.load_out.to_numpy()[::100]).astype(int)
    dif=lambda a:a.pressure_upwind.to_numpy()-a.pressure_downwind.to_numpy()
    y=dif(all_obs).reshape(2000,100)
    keys=sorted(range(1,101),key=lambda j:hashlib.sha256(('wind42%d'%j).encode()).hexdigest())
    outcome=np.array([y[levels==k][:3].mean()-dif(off).mean() for k in keys])
    X=np.array([[1,k/100,(k/100)**2] for k in keys])
    table=pd.read_csv(folder/'wind_policy.csv').set_index('policy')
    rng=np.random.default_rng(42)
    for policy in ['variance','diversity','random']:
        areas=[]
        for _ in range(2000 if policy=='random' else 1):
            idx=[0,1,2]
            if policy=='random':perm=rng.permutation(np.arange(3,80))
            err=[]
            for t in range(13):
                mat=np.vstack([X[idx],.1*np.eye(3)])
                beta=np.linalg.lstsq(mat,np.r_[outcome[idx],np.zeros(3)],rcond=None)[0]
                err.append(np.square(X[80:]@beta-outcome[80:]).mean())
                if t==12:break
                if policy=='random':idx.append(perm[t])
                else:
                    pool=np.setdiff1d(np.arange(80),idx)
                    if policy=='diversity':score=abs(np.array(keys)[pool,None]-np.array(keys)[idx]).min(1)
                    else:score=np.square(X[pool]@np.linalg.inv(np.linalg.qr(mat)[1])).sum(1)
                    idx.append(pool[np.argmax(score)])
            areas.append(np.dot([1]+[2]*11+[1],err)/24)
        np.testing.assert_allclose(table.loc[policy,'area'],np.mean(areas),atol=1e-9,rtol=0)
        if policy=='random':
            np.testing.assert_allclose(table.loc[policy,'random_mcse'],np.std(areas,ddof=1)/np.sqrt(2000),atol=1e-9,rtol=0)
    print('Independent least squares policy audit passed')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('folder',type=Path)
    verify(**vars(p.parse_args()))
