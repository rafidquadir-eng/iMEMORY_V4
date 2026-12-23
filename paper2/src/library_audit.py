"""Parse Biosciences 20260203 development summaries only. CC BY-NC 4.0."""
from parse_subset import archive,read
from scipy.sparse import csr_matrix
import numpy as np
import pandas as pd
import argparse,io,h5py
from pathlib import Path

def sparse(data,indices,indptr,shape):
    if not np.isfinite(data).all() or not (data>=0).all() or not np.array_equal(data,data.round()):
        raise ValueError('invalid counts')
    m=csr_matrix((data,indices,indptr),shape=shape)
    m.check_format(full_check=True)
    if any(len(np.unique(v))!=len(v) for v in np.split(indices,indptr[1:-1])):raise ValueError('duplicate')
    return m

def raw():
    r,z,panels=archive()
    base=None;order=None
    for name,files in zip(['CD14','B'],panels):
        frames=[];arrays=[];totals=[]
        for step,i in enumerate(files):
            with h5py.File(io.BytesIO(z.read(i)),'r') as f:
                s=f['X']
                assert s.attrs['encoding-type']=='csr_matrix'
                mat=sparse(s['data'][:],s['indices'][:],s['indptr'][:],s.attrs['shape'])
                exact=np.asarray(mat.astype('int64').sum(1)).ravel()
                orig=np.asarray(mat.astype('float32').sum(1)).ravel()
                mat.sum_duplicates()
                assert np.array_equal(exact,np.asarray(mat.astype('float64').sum(1)).ravel())
            ids,n,x,g,t=read(z,i)
            if order is None:order=sorted(ids)
            if base is None:base=g
            assert np.array_equal(g,base) and set(ids)==set(order) and (n>=20).all() and (exact>0).all()
            assert np.array_equal(exact,x.sum(1))
            take=[ids.index(k) for k in order]
            arrays.append(x[take]);totals.append(t[take])
            frames.append(pd.DataFrame(dict(panel=name,role='treated' if step else 'PBS',dtype=str(mat.dtype),
                above=exact>2**24,mismatch=exact!=t,final32=exact.astype('float32')!=t,sparse32=orig!=t,
                dense32=x.astype('float32').sum(1)!=t,features=mat.getnnz(1),cells=n,file=step)))
        yield name,np.stack(arrays),np.stack(totals),pd.concat(frames)

def losses(y):
    e,n,_=y.shape
    same=(y.sum(1,keepdims=True)-y)/(n-1)
    unseen=(same.sum(0,keepdims=True)-same)/(e-1)
    cost=lambda a:((a-y)**2).mean(2)
    other=np.mean([cost(np.roll(same,i,axis=0)) for i in range(1,e)],0)
    return np.stack([(y*y).mean(2),cost(unseen),cost(same),other])

def mix(x):return np.log2(1+x[1:])-np.log2(1+x[0])

def run(out):
    out.mkdir()
    store=[];rows=[];matched=[];views=[];details=[];null=[]
    for name,x,t,frame in raw():
        store.append(frame)
        exact=x.sum(2)
        good=(exact==t).all(0)
        v=x/exact[:,:,None]*1e6
        views.append((v,x))
        for denom,z in [('matrix',v),('supplied',x/t[:,:,None]*1e6)]:
            for cohort,ok in [('complete',good),('all',np.ones(len(good),bool))]:
                if ok.sum()<3:continue
                y=mix(z[:,ok])
                loss=losses(y)
                avg=loss.mean((1,2))
                rows.append([name,cohort,denom,y.shape[1],*avg,*((1-avg[1:]/avg[0])*100),
                             *np.sum(loss[1:].mean(2)<loss[0].mean(1),axis=1)])
                if denom=='supplied':continue
                e,n,_=y.shape
                rng=np.random.default_rng(42)
                ew=rng.multinomial(e,[1/e]*e,size=2000)/e
                nw=rng.multinomial(n,[1/n]*n,size=2000)/n
                for j,label in [(1,'all_other'),(3,'one_other')]:
                    diff=loss[j]-loss[2]
                    boot=((ew@diff)*nw).sum(1)
                    matched.append([name,cohort,label,diff.mean(),*np.quantile(boot,[.025,.975]),
                                    (diff.mean(1)>0).sum(),diff.mean(1).min(),diff.mean(1).max()])
                for axis in [0,1]:
                    risk=np.array([losses(np.delete(y,i,axis)).mean((1,2)) for i in range(y.shape[axis])])
                    for j,label in [(1,'double'),(2,'familiar'),(3,'one_other')]:
                        reduction=100*(1-risk[:,j]/risk[:,0])
                        details.append([name,cohort,['exposure','donor'][axis],label,len(risk),reduction.min(),reduction.max()])
                # Quadratic form for same-label leave-donor-out MSE after independent within-block shuffles.
                u=y.reshape(e*n,-1)
                gram=u@u.T/y.shape[-1]
                ids=np.arange(n)
                rng=np.random.default_rng(42)
                vals=[]
                for b in range(2001):
                    ix=np.arange(e*n).reshape(e,n)
                    if b:ix=rng.permuted(ix,axis=0)
                    sub=gram[ix[:,:,None],ix[:,None,:]]
                    vals.append((np.trace(sub,axis1=1,axis2=2)-sub.sum((1,2))/n).mean()*n/(n-1)**2)
                assert np.isclose(vals[0],avg[2])
                null.append([name,cohort,avg[2],np.mean(vals[1:]),100*(np.mean(vals[1:])/avg[0]-1),
                             np.sum(np.array(vals)<=vals[0])/2001])
    d=pd.concat(store)
    keys=['panel','role','dtype','above']
    d.groupby(keys).agg(rows=('cells','size'),mismatch=('mismatch','sum'),final32=('final32','sum'),
         sparse32=('sparse32','sum'),dense32=('dense32','sum'),median_features=('features','median'),
         median_cells=('cells','median')).to_csv(out/'library_reconciliation.csv')
    d.groupby(['panel','file']).agg(rows=('cells','size'),mismatch=('mismatch','sum'),
        above=('above','sum')).to_csv(out/'file_retention.csv')
    (a,b),(c,d)=views
    alpha=b[0].sum(1)/(b[0]+d[0]).sum(1)
    v=[(mix(a)+mix(c))/2,mix((a+c)/2),mix(alpha[None,:,None]*a+(1-alpha[None,:,None])*c),
       mix((b+d)/(b+d).sum(2,keepdims=True)*1e6)]
    parts=[]
    for i,j in [(0,1),(1,2),(2,3),(0,3)]:
        x,y=v[i],v[j]
        for cut in [0,.1,.25,.5,1]:
            ok=(x*y!=0)&(np.minimum(abs(x),abs(y))>=cut)
            valid=ok.sum((0,2))
            bad=((x*y<0)&ok).sum((0,2))
            if not valid.min():raise ValueError('empty group')
            p=bad/valid
            parts.append([i,j,cut,valid.sum(),bad.sum(),p.mean(),p.min(),p.max()])
    for title,cols,data in [
        ('immune_mse','lineage cohort denominator donors zero double familiar alternative double_pct familiar_pct alternative_pct double_wins familiar_wins other_wins',rows),
        ('matched_familiarity','lineage cohort training delta low high familiar_wins min max',matched),
        ('refits','lineage cohort excluded method count min_pct max_pct',details),
        ('alignment','lineage cohort observed shuffle increase_pct diagnostic_tail',null),
        ('mixture_sensitivity','left right cut eligible changes mean_donor min max',parts)]:
        pd.DataFrame(data,columns=cols.split()).to_csv(out/(title+'.csv'),index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
