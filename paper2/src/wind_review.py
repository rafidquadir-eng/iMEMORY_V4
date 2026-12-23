"""Prespecified retrospective wind tunnel benchmark. Only aggregate returns."""
import zipfile,hashlib,argparse
from pathlib import Path
import numpy as np
import pandas as pd

def require(ok):
    if not ok:raise ValueError('wind support or protocol failed')

def extract(p):
    require(hashlib.md5(p.read_bytes()).hexdigest()=='00d6abbdf42ed953ca94dc107067ea56')
    fields=['flag','load_in','load_out','pressure_upwind','pressure_downwind']
    with zipfile.ZipFile(p) as z:
        def read(key,n):
            name,=[k for k in z.namelist() if Path(k).name==key+'.csv']
            with z.open(name) as f:d=pd.read_csv(f,usecols=fields)
            require(len(d)==n and np.isfinite(d.values).all())
            require((d.load_in==d.load_out).all())
            d['pressure']=d.pressure_upwind-d.pressure_downwind
            return d
        base=read('fans_off',5000)
        require((base.load_in==0).all())
        d=read('random_loads_both',200000)
    by=d.groupby('flag')
    require(len(by)==2000 and by.size().eq(100).all() and by.load_in.nunique().eq(1).all())
    load=by.load_in.first()*100
    # Use commanded values reconstructed from the published generator.
    # Verify the independently recorded float channels against every command.
    require(np.array_equal(load.index,np.arange(2000)))
    assigned=np.array([float(f'{x:.2f}') for x in np.random.default_rng(42).uniform(size=2000)])
    require(np.max(abs(load.to_numpy()/100-assigned))<np.finfo(np.float32).eps)
    require(load.nunique()==len(np.unique(assigned)))
    a=pd.Series(np.rint(100*assigned).astype(int),index=load.index)
    require(np.array_equal(a,load.round().astype(int)))
    require(a.between(0,100).all())
    means=by.pressure.mean()-base.pressure.mean()
    out={i:means[a==i].iloc[:3].mean() for i in range(1,101) if (a==i).sum()>=3}
    require(len(out)>=75)
    return out

def surrogate(known,q):
    a=np.array(list(known))/100
    b=np.array(q)/100
    def predict(n):
        f=np.vander(a,n,increasing=True)
        g=np.vander(b,n,increasing=True)
        cov=np.linalg.inv(np.eye(n)+100*f.T@f)
        return g@cov@f.T@np.array(list(known.values()))*100, ((g@cov)*g).sum(1)
    y,var=predict(3)
    return y,var,predict(2)[0]

def choose(known,available,name):
    q=sorted(available,key=lambda i:hashlib.sha256(('wind42'+str(i)).encode()).digest())
    require(len(q)>0 and not set(q)&set(known) and len(set(q))==len(q))
    y,var,alt=surrogate(known,q)
    x=np.array(list(known))
    quartile=lambda u:(np.array(u)-1)//25
    values={'variance':var,'diversity':abs(np.array(q)[:,None]-x).min(1),
            'disagreement':(y-alt)**2,'energy':var*y**2,
            'class':-np.bincount(quartile(x),minlength=4)[quartile(q)]}
    return q[np.argmax(values[name])]

def evaluate(obs,out):
    order=sorted(obs,key=lambda i:hashlib.sha256(('wind42'+str(i)).encode()).digest())
    test=order[-20:]
    start=order[:3]
    pool=order[3:-20]
    rng=np.random.default_rng(42)
    summary=[];curves=[]
    for name in ['random','variance','diversity','class','disagreement','energy']:
        losses=[];cal=[]
        for _ in range(2000 if name=='random' else 1):
            known={i:obs[i] for i in start}
            history=[]
            path=rng.permutation(pool) if name=='random' else None
            for b in range(13):
                history.append(surrogate(known,test)[:2])
                if b<12:
                    i=path[b] if path is not None else choose(known,set(pool)-known.keys(),name)
                    require(i in pool and i not in known)
                    known[i]=obs[i]
            truth=np.array([obs[i] for i in test])
            losses.append([np.mean((y-truth)**2) for y,_ in history])
            cal.append([.01+v.mean() for _,v in history])
        areas=np.trapezoid(losses,axis=1)/12
        if name=='random':baseline=areas
        if name=='variance':ref=areas[0]
        summary.append([name,len(order),len(pool),len(test),len(areas),areas.mean(),areas.mean()-baseline.mean(),
                        areas.mean()-ref if name!='random' else None,
                        baseline.std(ddof=1)/np.sqrt(2000),np.mean(baseline>areas.mean())])
        for b,(e,v) in enumerate(zip(np.mean(losses,0),np.mean(cal,0))):
            curves.append([name,b,e,v,e-v])
    out.mkdir()
    cols='policy actions pool held paths area minus_random minus_variance random_mcse random_above'
    pd.DataFrame(summary,columns=cols.split()).to_csv(out/'wind_policy.csv',index=False,na_rep='NA')
    pd.DataFrame(curves,columns='policy cost mse working_variance gap'.split()).to_csv(out/'wind_curve.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    pin=Path(__file__).resolve().parents[1]/'reviews/20261223T010139Z/wind_protocol.json'
    require(hashlib.sha256(pin.read_bytes()).hexdigest()=='cbcb95dae92d569b4bb64db3c2069d11300b95570550ca632701b278e3c98a7a')
    evaluate(extract(args.source),args.output)
