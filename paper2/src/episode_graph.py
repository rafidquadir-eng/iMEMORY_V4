"""Optional torch synthetic exercise. No file inputs or outcome nodes."""
import csv, io, json, os, resource, sys, time
from pathlib import Path
import torch as t
from torch import nn

SEEDS=range(680,685)
STEPS=64
ATOL,RTOL=2e-5,1e-4

def require(ok):
    if not ok: raise ValueError("synthetic check failed")

def setup():
    require(os.getenv("CUBLAS_WORKSPACE_CONFIG")==":4096:8")
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False

def toy(seed,n):
    rng=t.Generator().manual_seed(seed)
    c=t.randn(n,2,generator=rng)  # two abstract baseline covariates
    x=t.randn(n,8,generator=rng)
    qc=t.rand(n,8,generator=rng)
    present=t.arange(n).remainder(4)[:,None].bitwise_and(t.tensor([1,2])).bool()
    # Synthetic signal includes a cross-view interaction. Missing features remain unobserved.
    y=c[:,0]-.5*c[:,1]+.6*x[:,1]+.6*x[:,4]+(x[:,:4]*x[:,4:]).mean(1)
    y=y+.25*t.randn(n,generator=rng)
    m=present.repeat_interleave(4,dim=1)
    return t.cat([c,x*m,qc*m,present],1),y

def stats(u):
    mask=t.cat([t.ones_like(u[:,:2]),u[:,18:].repeat_interleave(4,1)],1)
    x=u[:,:10]
    n=mask.sum(0)
    require((n>1).all())
    mu=x.sum(0)/n
    return mu,(((x-mu).square()*mask).sum(0)/n).sqrt().clamp_min(1e-6)

def scale(u,fit):
    z=(u[:,:10]-fit[0])/fit[1]
    return t.cat([z[:,:2],z[:,2:]*u[:,18:].repeat_interleave(4,1),u[:,10:]],1)

def edges(rewired):
    # Feature–module, module–cell state, cell state–compartment. Bidirectional per type.
    a=t.zeros(3,15,15)
    for i in range(8):
        j=8+(i+(1 if rewired and i>=4 else 0))%4
        a[0,i,j]=a[0,j,i]=1
    for i in range(4):
        j=12+i%2
        a[1,8+i,j]=a[1,j,8+i]=1
    a[2,12:14,14]=1
    a[2,14,12:14]=1
    return a

class Episode(nn.Module):
    def __init__(self,depth,mode='typed',dense=False):
        super().__init__()
        self.dense=dense
        self.register_buffer('adj',edges(mode=='rewire'))
        kinds=t.eye(4)[[0]*8+[1]*4+[2]*2+[3]]
        self.register_buffer('descriptor',t.cat([kinds,t.linspace(-1,1,15)[:,None]],1))
        self.stem=nn.Linear(8,8)
        self.layers=nn.ModuleList(nn.ModuleList(nn.Linear(8,8,bias=False)
                  for _ in range(1 if mode=='self' else 4)) for _ in range(depth))
        self.head=nn.Linear(44,1)

    def forward(self,u):
        n=len(u)
        visible=u[:,18:]
        on=t.cat([visible.repeat_interleave(4,1),u.new_ones(n,7)],1).T[:,:,None]
        abundance=t.cat([u[:,2:10],u.new_zeros(n,4),u[:,1:2].expand(-1,2),u[:,:1]],1)
        quality=t.cat([u[:,10:18],u.new_zeros(n,7)],1)
        h=t.cat([self.descriptor[:,None,:].expand(-1,n,-1),abundance.T[:,:,None],
                 quality.T[:,:,None],on],2)
        h=self.stem(h).tanh()*on
        adj=[a if self.dense else a.to_sparse().coalesce() for a in self.adj]
        for layer in self.layers:
            z=layer[0](h)
            for a,linear in zip(adj,layer[1:]):
                # Columns are disjoint episodes; include the active degree in the same multiply.
                f=t.cat([h,on],2).reshape(15,-1)
                z0=(a@f if self.dense else t.sparse.mm(a,f)).reshape(15,n,9)
                z=z+linear(z0[:,:,:8]/z0[:,:,8:].clamp_min(1))
            h=(h+z.tanh())*on
        pooled=[h[:4].mean(0),h[4:8].mean(0),h[8:12].mean(0),h[12:14].mean(0),h[14]]
        return self.head(t.cat([u[:,:2],visible,*pooled],1)).flatten()

def fit(net,x,y,steps):
    opt=t.optim.Adam(net.parameters(),lr=.01,weight_decay=.001,foreach=False)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred=net(x).flatten()
        loss=(pred-y).square().mean()
        require(t.isfinite(loss))
        loss.backward()
        grad=t.cat([p.grad.flatten() for p in net.parameters()])
        require(t.isfinite(grad).all())
        opt.step()
    return opt,pred.detach(),grad

def ridge(x,y,q,penalty=1.):
    mu=x.mean(0)
    a=x-mu
    w=t.linalg.solve(a.T@a+penalty*t.eye(x.size(1)),a.T@(y-y.mean()))
    return y.mean()+(q-mu)@w

def freeze(model,opt,x,mask,fit_stats):
    # Clone learnable parameters, registered graph buffers, optimizer tensors and training state.
    state=[*model.state_dict().values(),x,mask,*fit_stats]
    state+=[v for d in opt.state.values() for v in d.values() if t.is_tensor(v)]
    return [v.detach().clone() for v in state]

def one(seed):
    u,y=toy(seed,96)
    v,calibration=toy(seed+1000,32)
    q,_=toy(seed+2000,48)
    s=stats(u)
    x=scale(u,s)
    test=t.cat([scale(v,s),scale(q,s)])
    out={}
    ix=[0,1]
    for name,cols in [('baseline',ix),('flags',ix+[18,19]),('A',ix+list(range(2,6))+list(range(10,14))+[18]),
                      ('B',ix+list(range(6,10))+list(range(14,18))+[19]),('fusion',list(range(20)))]:
        out[name]=ridge(x[:,cols],y,test[:,cols])
    t.manual_seed(seed)
    w=t.randn(20,28)/20**.5
    out['projection']=ridge((x@w).tanh(),y,(test@w).tanh())
    for name in ['mlp','self','rewire','typed1','typed2']:
        t.manual_seed(seed)
        model=(nn.Sequential(nn.Linear(20,28),nn.Tanh(),nn.Linear(28,1)) if name=='mlp'
               else Episode(1 if name=='typed1' else 2,name))
        opt,_,_=fit(model,x,y,STEPS)
        model.eval()
        with t.no_grad():
            out[name]=model(test).flatten()
            if name=='typed2':
                before=freeze(model,opt,x,u[:,18:],s)
                altered=test.clone()
                altered[-1,2]+=10
                alt=model(altered)
                require(t.equal(alt[:-1],out[name][:-1]) and alt[-1]!=out[name][-1])
                require(all(t.equal(a,b) for a,b in zip(before,freeze(model,opt,x,u[:,18:],s),strict=True)))
    # Intercept and joint ridge weights on validation only. No evaluation labels in the model path.
    stack=t.stack([out[k] for k in ['A','B','fusion','mlp']],1)
    out['ensemble']=ridge(stack[:32],calibration,stack,.1)
    preds={}
    for k,p in out.items():
        require(t.isfinite(p).all())
        preds[k]=t.where(test[32:,18:].any(1),p[32:],out['baseline'][32:])
    for i in range(4):
        require(len(t.unique(test[32+i::4],dim=0))==12)
        require(len(t.unique(preds['typed2'][i::4]))==12)
    return preds

def run(out):
    rows=[]
    for seed in SEEDS:
        forecasts=one(seed)
        truth=toy(seed+2000,48)[1]
        for k,p in forecasts.items():
            d=p-truth
            rows.append([seed,k,len(d),float(d.square().mean()),float(d.abs().mean())])
    with (out/'typed_scores.csv').open('x') as f:
        a=csv.writer(f,lineterminator='\n')
        a.writerow(['seed','model','episodes','mse','mae'])
        a.writerows(rows)

def device_fixture(device,dense=False):
    t.manual_seed(680)
    net=Episode(2,dense=dense).to(device)
    u,y=toy(680,16)
    x=scale(u,stats(u)).to(device)
    y=y.to(device)
    initial=t.nn.utils.parameters_to_vector(net.parameters()).detach()
    if device=='cuda':
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats()
    tick=time.perf_counter()
    mm=x.T@x
    opt,before,grad=fit(net,x,y,1)
    after=t.nn.utils.parameters_to_vector(net.parameters()).detach()
    with t.no_grad(): pred=net(x)
    if device=='cuda':t.cuda.synchronize()
    seconds=time.perf_counter()-tick
    require((initial!=after).any() and grad.abs().max()>0)
    checkpoint=io.BytesIO()
    t.save((net.state_dict(),opt.state_dict()),checkpoint)
    checkpoint.seek(0)
    state,training=t.load(checkpoint,weights_only=True,map_location=device)
    replica=Episode(2,dense=dense).to(device)
    replica.load_state_dict(state)
    resumed=t.optim.Adam(replica.parameters(),foreach=False)
    resumed.load_state_dict(training)
    with t.no_grad(): require(t.equal(replica(x),pred))
    for a,b in zip(opt.state.values(),resumed.state.values(),strict=True):
        for k in ('step','exp_avg','exp_avg_sq'):
            require(t.equal(a[k].cpu(),b[k].cpu()))
    f=t.cat([mm.flatten(),before,grad,after,pred])
    require(f.device.type==device and f.dtype==t.float32 and t.isfinite(f).all())
    return f.cpu(),seconds

def verify():
    cpu,elapsed=device_fixture('cpu')
    reference,_=device_fixture('cpu',True)
    t.testing.assert_close(cpu,reference,atol=ATOL,rtol=RTOL)
    report=dict(torch=t.__version__,cpu_seconds=elapsed,atol=ATOL,rtol=RTOL,
                peak_cpu_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                dense_sparse_max_abs=float((cpu-reference).abs().max()),
                cuda_runtime=t.version.cuda,cuda_max_abs=None,cuda_status='unavailable',
                cuda_seconds=None,cuda_peak_bytes=None,cpu_reload=True,
                invalid_gradients=0,device_fallbacks=0)
    if t.cuda.is_available():
        require(t.version.cuda is not None and t.cuda.get_device_capability()[0]>0)
        gpu,elapsed=device_fixture('cuda')
        t.testing.assert_close(cpu,gpu,atol=ATOL,rtol=RTOL)
        report.update(cuda_seconds=elapsed,cuda_max_abs=float((gpu-cpu).abs().max()),
                      cuda_peak_bytes=t.cuda.max_memory_allocated(),cuda_status='passed')
    return report

if __name__=='__main__':
    setup()
    dest=Path(sys.argv[1])
    dest.mkdir(mode=0o700)
    with (dest/'typed_device.json').open('x') as f:
        json.dump(verify(),f,indent=2)
        f.write('\n')
    run(dest)
