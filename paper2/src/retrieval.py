"""Separated preparation and scoring. Private matrices, public aggregate score tables."""
import sys
import numpy as np
import pandas as pd
from development import chemical,labels,cosine
from jump_replay import table
from scipy.stats import rankdata

def norm(x,controls):
    center=np.nanmedian(controls,0)
    mad=np.nanmedian(abs(controls-center),0)
    ok=np.isfinite(mad)&(mad>0)
    a=np.zeros_like(x)
    a[:,ok]=(x[:,ok]-center[ok])/mad[ok]
    return np.clip(np.nan_to_num(a,nan=0,posinf=0,neginf=0),-5,5),ok

def prepare():
    d=pd.read_csv('private_split.csv',dtype=str,keep_default_na=False)
    blocks=[]
    features=None
    qc=[]
    for i in range(10):
        a=pd.read_parquet(f'inputs/gallery{i}.parquet')
        a.columns=a.columns.str.removeprefix('Metadata_')
        keys=['Source','Plate','Well']
        f=[k for k in a if k not in keys]
        if features is None:features=f
        assert features==f
        v=d[d.plate_order==str(i)].merge(a,on=keys,validate='1:1')
        assert len(v)==384
        x=v[f].to_numpy(float)
        ctrl=v.vehicle=='True'
        assert ctrl.sum()==32
        z,mask=norm(x,x[ctrl])
        keep=v.role!='unused'
        blocks.append((v.loc[keep,'JCP2022'].to_numpy(str),z[keep],mask))
        qc.append([i,len(f),np.sum(~np.isfinite(x)),mask.sum()])
    common=np.logical_and.reduce([blocks[i][2] for i in (0,2,4)])
    pd.DataFrame(qc,columns='plate dimensions missing valid_scale'.split()).assign(retained=common.sum()).to_csv('preprocessing_lineage.csv',index=False)
    def block(indices):
        ids=np.concatenate([blocks[i][0] for i in indices])
        order=np.argsort(ids)
        return ids[order],np.vstack([blocks[i][1] for i in indices])[order][:,common]
    g,x=block([0,2,4])
    c=table('compound.csv.gz').set_index('JCP2022')
    data=dict(gallery=g)
    for part,i in [('val',6),('test',9),('same',8)]:
        q,y=block([i])
        assert len(set(np.r_[g,q]))==len(g)+len(q)
        sc,t=chemical(c.loc[np.r_[g,q]])
        assert not set(sc[:len(g)])&set(sc[len(g):])
        data[part]=q
        data[part+'_structure']=t[len(g):,:len(g)]
        data[part+'_morphology']=cosine(np.vstack([x,y]))[len(g):,:len(g)]
        data[part+'_activity']=-abs(np.linalg.norm(y,axis=1)[:,None]-np.linalg.norm(x,axis=1))
    assert np.array_equal(data['same'],data['test']) and not set(data['val'])&set(data['test'])
    np.savez('blind.npz',**data)

def qc():
    # Diagnose residual site and plate effects after locking measured profiles.
    from sklearn.linear_model import RidgeClassifier
    from sklearn.metrics import balanced_accuracy_score
    d=pd.read_csv('private_split.csv',dtype=str)
    records=[]
    for pair in range(5):
        views=[]
        for i in [2*pair,2*pair+1]:
            a=pd.read_parquet(f'inputs/gallery{i}.parquet')
            a.columns=a.columns.str.removeprefix('Metadata_')
            keys=['Source','Plate','Well']
            f=[k for k in a if k not in keys]
            v=d[d.plate_order==str(i)].merge(a,on=keys,validate='1:1')
            x=v[f].to_numpy(float)
            z,_=norm(x,x[v.vehicle=='True'])
            view=pd.DataFrame(z,index=v.JCP2022)
            views.append(view[~view.index.duplicated(keep=False)])
        ids=views[0].index.intersection(views[1].index)
        a,b=[v.loc[ids].values for v in views]
        s=cosine(np.vstack([a,b]))[:len(a),len(a):]
        null=s[~np.eye(len(a),dtype=bool)]
        records.append([pair,len(a),np.diag(s).mean(),null.mean(),(s.argmax(1)==np.arange(len(a))).mean()])
        if pair==0:train=np.vstack([a,b])
        if pair==4:test=np.vstack([a,b])
    classes=lambda x:np.repeat([0,1],len(x)//2)
    site=RidgeClassifier().fit(train,classes(train)).predict(test)
    pd.DataFrame(records,columns='pair unique_matches mean_cos negative top1'.split()).assign(
        site_accuracy_first_to_last=balanced_accuracy_score(classes(test),site)).to_csv('replicate_qc.csv',index=False)

def orders(v):
    assert np.isfinite(v).all()
    return np.argsort(-v,axis=1,kind='stable')

def scores(v,y,g):
    good=g[orders(v)]==y[:,None]
    n=good.sum(1)
    prec=good.cumsum(1)/np.arange(1,len(g)+1)
    return np.c_[(good*prec).sum(1)/n.clip(1),good[:,0],*[good[:,:k].sum(1)/n.clip(1) for k in [5,10]]]

def evaluate():
    d=np.load('blind.npz')
    y0=labels()
    g=y0.loc[d['gallery']].values
    rng=np.random.default_rng(42)
    rows=[];unique=[];contrasts=[];pr=[]
    for phase in ['val','test','same']:
        y=y0.loc[d[phase]].values
        keep=np.isin(y,g)
        targets,ix,n=np.unique(y[keep],return_inverse=True,return_counts=True)
        assert len(n)
        def macro(v):return np.bincount(ix,weights=v[keep])/n
        t,m=[d[phase+'_'+k] for k in ['structure','morphology']]
        tr,mr=[rankdata(v,method='ordinal',axis=1) for v in [-t,-m]]
        combo=lambda w:-((1-w)*tr+w*mr)
        if phase=='val':
            grid=np.arange(5)/4
            w=grid[np.argmax([macro(scores(combo(k),y,g)[:,0]).mean() for k in grid])]
        freq=np.broadcast_to(np.array([(g==k).sum() for k in g]),t.shape)
        models=dict(structure=t,morphology=m,fusion=combo(w),activity=d[phase+'_activity'],
            random=rng.random(t.shape),lab=np.zeros_like(t),frequency=freq,average=(t+m)/2)
        results={}
        for name,v in models.items():
            a=scores(v,y,g)
            results[name]=a
            rows.append([phase,name,len(g),len(y),keep.sum(),len(n),w,macro(a[:,0]).mean(),a[:,0].mean(),*a[:,1:].mean(0)])
            hits=g[orders(v)]==y[:,None]
            for k in [1,5,10,25,50,100,len(g)]:
                h=hits[:,:k].sum(1)
                pr.append([phase,name,k,h.mean()/k,(h/hits.sum(1).clip(1)).mean()])
        s,m=[results[k][:,1].astype(bool) for k in ('structure','morphology')]
        unique.append([phase,(s&m).sum(),(s&~m).sum(),(~s&m).sum(),(~s&~m).sum()])
        diff=macro(results['fusion'][:,0]-results['structure'][:,0])
        boot=rng.choice(diff,(2000,len(n))).mean(1)
        null=[]
        for _ in range(1000):
            z=rng.permutation(y)
            use=np.isin(z,g)
            codes=np.searchsorted(targets,z[use])
            u=scores(combo(w),z,g)[:,0]-scores(t,z,g)[:,0]
            null.append((np.bincount(codes,weights=u[use])/n).mean())
        contrasts.append([phase,diff.mean(),*np.quantile(boot,[.025,.975]),np.mean(null),
                          (1+np.sum(null>=diff.mean()))/1001])
    for name,values,cols in [('retrieval_primary',rows,'split model gallery all retrievable targets weight macro_AP all_AP top1 recall5 recall10'),
      ('matched_nulls',contrasts,'split delta low high shuffled_mean upper_tail_diagnostic'),
      ('retrieval_ablation',unique,'split both structure_only morphology_only neither'),
      ('retrieval_curve',pr,'split model k precision recall')]:
        pd.DataFrame(values,columns=cols.split()).to_csv(name+'.csv',index=False,float_format='%.10g')

if __name__=='__main__':{'prepare':prepare,'score':evaluate,'qc':qc}[sys.argv[1]]()
