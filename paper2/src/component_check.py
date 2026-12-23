"""CPU component adaptation of APOLLO v0 (Zhang et al., Zenodo 17841315, CC BY 4.0).
Runs only digest-pinned model definitions with a replacement dense layer.
No original notebooks, STACI code, trained weights or experimental data.
"""
from pathlib import Path
import argparse,hashlib,sys,types,zipfile
import numpy as np

def run(source,out,modern):
    import torch
    import torch.nn as nn
    from torch.nn import functional as F
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    v=('3.12.3','2.6.0+cpu') if modern else ('3.10.8','1.13.1+cpu')
    if (sys.version.split()[0],str(torch.__version__))!=v:raise ValueError('runtime')
    if hashlib.sha256(source.read_bytes()).hexdigest()!='3d4bd739af96675fce2eb0c005757fcab91cdc0772ea175397c79bb54297814e':
        raise ValueError('unreviewed source')
    with zipfile.ZipFile(source) as z:code=z.read('uhlerlab-APOLLO-7f8893c/atac_rna/model_lord.py')
    if hashlib.sha256(code).hexdigest()!='f51a79fbd6982d0ee5c81a180140c8f8800d0c49325818e7dd53d2a08d0d4b43':
        raise ValueError('definitions')
    class Dense(nn.Sequential):
        def __init__(self,a,b,p,act,batchnorm):
            super().__init__(nn.Dropout(p),nn.Linear(a,b,bias=False),nn.BatchNorm1d(b) if batchnorm else nn.Identity())
            self.fn=act
        def forward(self,x):return self.fn(super().forward(x))
    layer=types.ModuleType('layers')
    layer.FC=Dense
    if 'layers' in sys.modules:raise RuntimeError('require isolated process')
    sys.modules['layers']=layer
    m=types.ModuleType('component')
    exec(compile(code,'pinned_model','exec'),m.__dict__)
    enc=m.fc_encode_l4(8,12,8,8,3,2,0.)
    dec=m.fc_decode_l4(6,5,12,0.)
    params=list(enc.parameters())+list(dec.parameters())
    opt=torch.optim.SGD(params,lr=.025)
    rng=np.random.default_rng(42)
    x=torch.tensor(rng.normal(size=(48,8)),requires_grad=True)
    y=torch.tensor((x.detach().numpy()[:,:6]>0).astype(float))
    with torch.no_grad():
        for p in params:p.copy_(torch.tensor(rng.normal(size=p.shape)*.2))
    flat=lambda a:torch.cat([p.detach().flatten() for p in a]).numpy()
    values={'input':x.detach().numpy(),'initial':flat(params)}
    curve=[]
    for i in range(101):
        opt.zero_grad(set_to_none=True)
        x.grad=None
        z=torch.cat(enc(x),1)
        pred=dec(z)
        loss=F.binary_cross_entropy_with_logits(pred,y)
        loss.backward()
        curve.append(loss.item())
        if i==0:values.update(output=flat([pred,z]),grad=flat([x.grad]+[p.grad for p in params]))
        opt.step()
        if i==0:values.update(step=flat(params))
    values['curve']=np.array(curve)
    if not all(np.isfinite(v).all() for v in values.values()):raise ValueError('nonfinite')
    with out.open('xb') as f:np.savez(f,**values)
    print(v,np.__version__,torch.cuda.is_available(),len(values['step']),curve[0],curve[-1])

def compare(a,b):
    import csv
    left,right=np.load(a),np.load(b)
    with open('parity.csv','x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['stage','size','max_abs','within_tolerance'])
        for k in ['input','initial','output','grad','step','curve']:
            e=np.max(abs(left[k]-right[k]))
            w.writerow([k,left[k].size,e,e<=1e-9])
            np.testing.assert_allclose(left[k],right[k],rtol=0,atol=1e-9)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['legacy','modern','compare'])
    p.add_argument('first',type=Path)
    p.add_argument('second',type=Path)
    a=p.parse_args()
    if a.action=='compare':compare(a.first,a.second)
    else:run(a.first,a.second,a.action=='modern')
