"""Synthetic paired views only. Run in a fresh output directory."""
import csv,sys
import numpy as np

CASES=('base','small','weak','private','mismatch','shuffled','noise','x_only','batch')


def generate(seed,case):
    rng=np.random.default_rng(seed)
    z,u,v=rng.normal(size=(3,500,1))
    batch=rng.choice([-2.,2.],(500,1))*(case=='batch')
    shared=.25 if case=='weak' else 1.
    private=2. if case=='private' else 1.
    def view(w,signal):
        vectors=rng.normal(size=(3,6))
        vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
        factors=np.hstack([shared*z,private*w,batch])
        return signal*(factors@vectors)+rng.normal(0.,.5,(500,6))
    x=view(u,case!='noise')
    y=view(v,case not in ('noise','x_only'))
    n=50 if case=='small' else 200
    order=rng.permutation(n)
    def permute(k):
        p=np.arange(n)
        p[order[:k]]=np.roll(order[:k],1)
        assert np.sum(p!=np.arange(n))==k
        return p
    k={'mismatch':n//4,'shuffled':n}.get(case,0)
    return x-x[:n].mean(0),y-y[:n].mean(0),z,v,permute(k),permute(n)


def fit(x,y):
    return np.linalg.lstsq(x,y,rcond=None)[0]


def pc(x):
    return np.linalg.svd(x,full_matrices=False)[2][:1].T


def whiten(x):
    d,q=np.linalg.eigh(x.T@x/len(x)+.1*np.eye(x.shape[1]))
    return (q/np.sqrt(d))@q.T


def axes(x,y,method):
    if method=='PCA': return pc(x),pc(y)
    a,b=whiten(x),whiten(y)
    left,_,right=np.linalg.svd(a@x.T@y@b)
    return a@left[:,:1],b@right[:1].T


def r2(y,estimate):
    return 1-np.sum((y-estimate)**2)/np.sum(y**2)


def probe(axis,latent):
    a=axis-axis[200:300].mean(0)
    b=latent-latent[200:300].mean(0)
    return r2(b[300:],a[300:]@fit(a[200:300],b[200:300]))


def evaluate(data,method):
    x,y,z,v,order,shuffled=data
    p=shuffled if method=='shuffleCCA' else order
    n=len(p)
    ax,ay=axes(x[:n],y[p],method)
    xs,ys=x@ax,y@ay
    forecast=xs[300:]@fit(xs[:n],y[p])
    cross=r2(y[300:],forecast)
    def components(view,axis):
        residual=view-axis@fit(axis[:n],view[:n])
        private=residual@pc(residual[:n])
        both=np.hstack([axis,private])
        recon=[a[300:]@fit(a[:n],view[:n]) for a in (axis,private,both)]
        scores=[r2(view[300:],h) for h in recon]
        error=view[300:]-recon[-1]
        return scores,error-error.mean(0),private
    _,rx,_=components(x,xs)
    (s,t,b),ry,yp=components(y,ys)
    norm=np.linalg.norm
    rv=norm(rx.T@ry)/np.sqrt(norm(rx.T@rx)*norm(ry.T@ry))
    return [cross,probe(ys,z),probe(yp,v),s,t,b,b-s,b-t,rv]


def run(phase):
    seeds={'dev':[919],'eval':range(920,930)}[phase]
    methods=['PCA','CCA','shuffleCCA']
    with open('synthetic_recovery.csv','x') as f,open('view_metrics.csv','x') as g:
        details=csv.writer(f,lineterminator='\n')
        diffs=csv.writer(g,lineterminator='\n')
        details.writerow('case method x_to_y latent_z latent_v y_first y_private y_both add_private add_first residual_sqrt_rv'.split())
        diffs.writerow('case seeds cca_minus_pca mcse cca_minus_shuffle mcse_shuffle'.split())
        for case in CASES:
            rows=[]
            for seed in seeds:
                data=generate(seed,case)
                rows.append([evaluate(data,m) for m in methods])
            scores=np.asarray(rows)
            if not np.isfinite(scores).all(): raise ValueError(case)
            for m,values in zip(methods,scores.mean(0)):
                details.writerow([case,m,*values.round(6)])
            result=[]
            for j in (0,2):
                d=scores[:,1,0]-scores[:,j,0]
                result.extend([d.mean(),d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else np.nan])
            diffs.writerow([case,len(seeds),*np.round(result,6)])


if __name__=='__main__':
    run(sys.argv[1])
