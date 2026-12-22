"""Check pooled forecasts with primal ridge and private arrays."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from pathlib import Path
import hashlib
d=np.load('panel.npz')
x=d['x']
out=[]
digest=hashlib.sha256()
for j,indices in enumerate(d['rows']):
    values=[]
    for i,k in enumerate(indices):
        role='train' if i<96 else 'test'
        for off in [8400321923,5605016275]:
            b=(Path(role)/f'{k}-{off}').read_bytes()
            digest.update(b)
            if off==8400321923:values.append(np.frombuffer(b,dtype='<f8'))
            else:assert np.all(np.frombuffer(b,dtype='<f8')>0)
    y=np.asarray(values)
    assert np.isfinite(y).all()
    fit=np.load(f'fit{j}.npz')
    a=x@x[:96].T
    for i in range(96):a[i,i]=0
    msg=np.array([np.average(x[:96],weights=u,axis=0) if u.sum() else np.zeros(x.shape[1]) for u in a])
    for name,t in [('ridge',x),('message',np.hstack([x,msg]))]:
        z=Ridge(solver='cholesky').fit(t[:96],y[:96]).predict(t[96:])
        if not np.allclose(z,fit[name],atol=1e-9,rtol=0):raise ValueError('prediction mismatch')
    for name in fit.files:
        if name=='mask':continue
        error=np.array([np.mean((z[d['g']!=k]-row[d['g']!=k])**2) for row,z,k in zip(y[96:],fit[name],d['ids'][96:])])
        out.append([name,j,error.mean()])
summary=pd.DataFrame(out,columns=['method','context','loss']).groupby('method').loss.mean()
ref=pd.read_csv('paired_effects.csv').query('task=="identity"').set_index('method')
np.testing.assert_allclose(summary,ref.loc[summary.index].mse,atol=1e-10,rtol=0)
print('pooled summary subset SHA256',digest.hexdigest())
assert digest.hexdigest()=='e4c3e4c84f541fe3147e5dd24b9ab222005a1440d986597f950e874d2ea61738'
