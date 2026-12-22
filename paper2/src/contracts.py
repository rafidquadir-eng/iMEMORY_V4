"""Synthetic fixtures only. No data reader or clinical evaluation."""
import numpy as np

def eligible(records):
    seen=set()
    for r in records:
        if r['donor']!=r['owner'] or r['feature_day'] is None or not np.isfinite(r['feature_day']) or r['feature_day']>0:return False
        if r['modalities']!={'A','B'} or r['specimen'] in seen:return False
        seen.add(r['specimen'])
        visits=r['visits']
        if len(visits)!=2:return False
        for (day,unit,value,censor),target in zip(visits,[0,168]):
            if day!=target or unit!='g/g' or censor is not False or value is None or not np.isfinite(value) or value<=0:return False
    return bool(records) and len(set(v['donor'] for v in records))==len(records)

def toy(x,order,unused_sink):
    if not np.isfinite(x).all():raise ValueError('missing')
    # Outcome sink is downstream. Never concatenate it to any feature.
    gene,pathway,cell,marker,module=x[:,order]
    for _ in range(2):
        module=module+np.mean([gene,pathway,cell,marker],axis=0)
        cell=cell+marker
    return module.mean()
