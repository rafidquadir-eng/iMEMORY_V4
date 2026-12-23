"""Post-hoc plate-first analysis. Purge shared scaffolds and both sets of plates."""
from rosetta_transfer import *
import itertools

def batch_labels(plates):
    link=np.eye(len(plates),dtype=bool)
    for i,j in itertools.combinations(range(len(plates)),2):
        if plates[i]&plates[j]:link[i,j]=True
    return connected_components(link,directed=False)[1]

def plate_splits(c,l,z):
    blocks=batch_labels(c)
    check(len(set(blocks))>=5)
    for tr,te in GroupKFold(5,shuffle=True,random_state=325).split(z,groups=blocks):
        for plate in (c,l):
            used=set().union(*(plate[j] for j in te))
            tr=np.array([i for i in tr if not used&plate[i]],int)
        clean=tr[~np.isin(z[tr],z[te])]
        yield tr,clean,te

def compare(root,out):
    out.mkdir(mode=0o700)
    x,y,b,w,c,l,z,*_=prepare(root)
    folds=list(plate_splits(c,l,z))
    pd.DataFrame([[i,len(t),len(tr),len(te)] for i,(t,tr,te) in enumerate(folds)],
        columns='fold plates_only after_cluster_purge test'.split()).to_csv(out/'plate_first_gate.csv',index=False)
    if all(len(tr)>=50 and len(te)>=10 for _,tr,te in folds):
        rows=[losses(x,y,b,w,tr,te) for _,tr,te in folds]
        d=pd.concat(rows).sort_index()
        summarize(d,z).to_csv(out/'plate_first.csv',index_label='model')
        pd.DataFrame([r.mean() for r in rows]).to_csv(out/'plate_fold_mse.csv',index_label='fold')
if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
