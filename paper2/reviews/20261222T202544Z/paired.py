"""Paired development study. APOLLO-inspired linear approximation only."""
import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import autograd.numpy as a
from autograd import grad
from autograd.misc.optimizers import adam

def ridge(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)

def white(x):
    d,v=np.linalg.eigh(x.T@x/len(x))
    return (v/np.sqrt(d+.1))@v.T

def latent(x,y,t,seed):
    rng=np.random.default_rng(seed)
    n,p,q=len(x),x.shape[1],y.shape[1]
    init=[rng.normal(0,.1,s) for s in [(n,3)]*3+[(3,p),(3,q),(6,p),(6,q)]]
    def objective(par,i):
        z,u,v=[h+rng.normal(0,.1,(n,3)) for h in par[:3]]
        hats=(a.dot(z,par[3]),a.dot(z,par[4]),
              a.dot(a.concatenate([z,u],axis=1),par[5]),a.dot(a.concatenate([z,v],axis=1),par[6]))
        return sum(a.mean((h-r)**2) for h,r in zip(hats,[x,y,x,y]))+.001*sum(a.mean(h*h) for h in par[:3])
    def gradient(par,i):
        g=grad(objective)(par,i)
        assert all(np.isfinite(v).all() for v in g)
        return g
    z,u,v,b,c,d,e=adam(gradient,init,step_size=.03,num_iters=150)
    encode=ridge(x,np.c_[z,u])
    h=t@encode
    np.testing.assert_array_equal(h,t@encode)
    shared=h[:,:3]@d[:3]
    private=h[:,3:]@d[3:]
    return h[:,:3]@c,(shared,private,shared+private)

def models(x,y,t,seed):
    w=white(x)
    cross=w@(x.T@y/len(x))@white(y)
    cca=w@np.linalg.svd(cross,full_matrices=False)[0][:,:3]
    pc=np.linalg.svd(x,full_matrices=False)[2][:3].T
    proj=lambda b:t@b@ridge(x@b,y)
    pred,recon=latent(x,y,t,seed)
    return dict(mean=np.zeros_like(pred),ridge=t@ridge(x,y),pcr=proj(pc),
                rcca=proj(cca),latent=pred),recon

def shuffle(i,groups,rng):
    ix=i.copy()
    for k in np.unique(groups[i]):
        pos=rng.permutation(np.flatnonzero(groups[i]==k))
        assert len(pos)>1
        ix[pos]=i[np.roll(pos,1)]
    assert np.all(i!=ix) and set(ix)==set(i) and np.all(groups[i]==groups[ix])
    return ix

def run(src,out):
    for line in Path(__file__).with_name('mouse.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((src/f).read_bytes()).hexdigest()==h
    tab=lambda name:pd.read_csv(src/(name+'.csv'))
    gene,lipid=[tab(k).to_numpy(float) for k in ('gene','lipid')]
    diet,geno=[tab(k).to_numpy().ravel() for k in ('diet','genotype')]
    assert gene.shape==(40,120) and lipid.shape==(40,21)
    assert diet.shape==geno.shape==(40,) and not pd.isna(np.c_[diet,geno]).any()
    assert all(np.isfinite(z).all() and len(np.unique(z,axis=0))==40 for z in (gene,lipid))
    groups=np.unique(np.c_[diet.astype(str),geno.astype(str)],axis=0,return_inverse=True)[1]
    assert len(np.unique(diet))==5 and len(np.unique(geno))==2 and np.array_equal(np.bincount(groups),np.full(10,4))
    rows,parts=[],[]
    def standard(z,tr):
        mu,sd=z[tr].mean(0),z[tr].std(0)
        sd[sd==0]=1
        return (z-mu)/sd,mu,sd
    def mse(x,y):return np.mean((x-y)**2)
    for fold,level in enumerate(sorted(set(diet))):
        i,j=np.flatnonzero(diet!=level),np.flatnonzero(diet==level)
        assert len(i)==32 and len(j)==8 and not set(diet[i])&set(diet[j])
        rs=np.random.default_rng(909+fold)
        controls={'true':i,'global':shuffle(i,np.zeros(40),rs),'within':shuffle(i,groups,rs)}
        for direction,a0,b0 in [('gene_lipid',gene,lipid),('lipid_gene',lipid,gene)]:
            x,m,s=standard(a0,i)
            y,b,t=standard(b0,i)
            ref=mse(b0[j],b)
            assert ref>0
            for kind,iy in controls.items():
                predictions,recon=models(x[i],y[iy],x[j],903+fold)
                for name,pred in predictions.items():
                    value=mse(b0[j],b+t*pred)
                    assert np.isfinite(value)
                    rows.append([fold,direction,kind,name,value,ref])
                base=mse(a0[j],m)
                err=[mse(a0[j],m+s*r) for r in recon]
                parts.append([direction,kind,base,*err,err[0]-err[2],err[1]-err[2]])
    out.mkdir(mode=0o700)
    df=pd.DataFrame(rows,columns='fold direction pairs model mse ref'.split())
    def save(r,n):r.to_csv(out/(n+'.csv'),index=False,float_format='%.9g')
    names=['direction','pairs','model']
    summary=df.groupby(names,as_index=False)[['mse','ref']].mean()
    summary['r2']=1-summary.mse/summary.ref
    summary['n_mice']=40
    summary['n_diets']=5
    save(summary,'view_metrics')
    parts=pd.DataFrame(parts,columns='input_direction pairs ref shared private combined add_private add_shared'.split())
    save(parts.groupby(['input_direction','pairs'],as_index=False).mean(numeric_only=True),'shared_specific')
    gaps=[]
    for (direction,model),block in df.groupby(['direction','model']):
        wide=block.pivot(index='fold',columns='pairs',values='mse')
        assert wide.shape==(5,3) and not wide.isna().any().any()
        for control in ['global','within']:
            d=wide['true']-wide[control]
            gaps.append([direction,model,control,d.mean(),d.min(),d.max(),d.mean()/block.ref.mean()])
    save(pd.DataFrame(gaps,columns='direction model control true_minus_control min max relative'.split()),'batch_controls')
    save(pd.DataFrame([['published_order',40,40,40,10,5,32,8]],
        columns='join gene_rows lipid_rows paired genotype_diet_cells outer_diets train test'.split()),'pairing_audit')

def smoke():
    r=np.random.default_rng(19)
    x,y=r.normal(size=(16,7)),r.normal(size=(16,4))
    p,_=models(x[:12],y[:12],x[12:],903)
    y[12:]+=1000
    q,_=models(x[:12],y[:12],x[12:],903)
    for k in p:assert np.isfinite(p[k]).all() and np.array_equal(p[k],q[k])

if __name__=='__main__':
    smoke()
    if len(sys.argv)>1:run(*map(Path,sys.argv[1:]))
