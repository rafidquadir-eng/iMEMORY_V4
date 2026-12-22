"""Exploratory restriction to the three supported stronger color runs."""
from pathlib import Path
import sys,zipfile
import pandas as pd
import numpy as np
import stress

def main(path):
    ref,mid=stress.read(path)
    forecasts={k:stress.evaluate(a,mid) for k,a in [('full',ref),('early',ref[:2250]),('late',ref[2250:])]}
    with zipfile.ZipFile(path) as z:
        def frame(s):
            with z.open('lt_interventions_standard_v1/uniform_'+s+'.csv') as f:return pd.read_csv(f)
        raw=frame('reference')
        times=[raw.timestamp]+[frame(k+'_mid').timestamp for k in stress.inputs]
        y=[]
        for i,key in enumerate(stress.inputs[:3]):
            df=frame(key+'_strong')
            times.append(df.timestamp)
            assert len(df)==1000 and set(df[key])==set(range(171,256))
            control=raw[stress.outputs].iloc[4500+i*500:5000+i*500]
            y.append((df[stress.outputs].mean()-control.mean())/ref.std(0)[-4:])
        assert len(np.unique(np.concatenate(times)))==24000
    y=np.array(y)
    rows=[]
    for name,pred in forecasts.items():
        losses={k:np.mean((v[:3]-y[:,None,:])**2,axis=(1,2)) for k,v in pred.items()}
        for k,v in losses.items():
            assert np.isfinite(v).all() and len(v)==3
            diff=v-losses['ridge']
            rows.append((name,k,v.mean(),diff.mean(),diff.min(),diff.max(),(diff<0).sum(),(diff>0).sum()))
    table=pd.DataFrame(rows,columns='window method mse difference low high wins losses'.split())
    print(table.to_csv(index=False,float_format='%.10g'),end='')
if __name__=='__main__':main(Path(sys.argv[1]))
