"""Deterministic audit of released aggregates. Run from paper2, without model calls."""
import csv, hashlib, json, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

def review(wp):
    task=json.loads(Path('TASK_BOARD.json').read_text())['next_session']
    return Path(next(t['review'] for t in task if t['id']==wp)).parent

def fault_tests():
    content=b'synthetic signaling fixture'
    good=dict(groups=({0,1},{2,3}),columns=['x','y'],digest=hashlib.sha256(content).hexdigest(),
              models={'conditional','marginal','deletion'},metric='row_f1')
    faults=dict(groups=({0,1},{1,3}),columns=['y','x'],digest='0'*64,
                models={'conditional','deletion'},metric='stale')
    def checks(r):
        a,b=r['groups']
        return dict(groups=a.isdisjoint(b),columns=r['columns']==['x','y'],
            digest=hashlib.sha256(content).hexdigest()==r['digest'],
            models={'conditional','marginal','deletion'}<=r['models'],
            metric=r['metric'] in {'row_f1':.5})
    assert all(checks(good).values())
    for k,v in faults.items():
        assert [name for name,ok in checks({**good,k:v}).items() if not ok]==[k]
    return len(faults)

def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    assert fault_tests()==5
    table=lambda wp,n:pd.read_csv(review(wp)/(n+'.csv'),keep_default_na=False)
    m=table('05','split_metrics')
    assert len(m)==90 and not m.duplicated(['seed','model','split','weights']).any()
    for row in m[m.weights=='family'].itertuples():
        c=np.fromstring(row.weighted_confusion_true_by_pred,sep='|').reshape(6,6)
        assert abs(c.sum()-829)<1e-4
        np.testing.assert_allclose(np.diag(c)/c.sum(1),np.fromstring(row.recall,sep='|'),atol=1e-6)
        assert abs(row.macro_f1-(2*np.diag(c)/(c.sum(0)+c.sum(1))).mean())<1e-6
    p=m[m.weights=='row'].pivot(index=['seed','model'],columns='split',values='macro_f1')
    for r in table('05','paired_uncertainty').itertuples():
        delta=(p.row-p[r.split]).unstack()
        result=delta[r.model]-(delta.majority if r.contrast=='excess' else 0)
        assert abs(result.mean()-r.estimate)<1e-7
        np.testing.assert_allclose(result,[r.seed42,r.seed43,r.seed44],atol=1e-7)
    scores=table('06','forecast_by_setting')
    assert len(scores)==30
    for _,g in scores.groupby(['alpha','ess','weight']):
        a=g.aware_mix>g.aware_cond
        b=g.aware_mix>g.blind_marg
        assert (a.sum(),b.sum(),(a&b).sum())==(4,1,0)
    ab=table('08','ablations').pivot(index='seed',columns='model',values='mse')
    assert ab.shape==(10,7)
    for r in table('08','ood_metrics').itertuples():
        d=ab[r.model]-ab.ridge
        np.testing.assert_allclose([d.mean(),d.sem()],[r.minus_ridge,r.paired_mcse],atol=1e-7)
    v=table('09','synthetic_recovery').pivot(index='case',columns='method',values='x_to_y')
    for r in table('09','view_metrics').itertuples():
        x=v.loc[r.case]
        np.testing.assert_allclose([x.CCA-x.PCA,x.CCA-x.shuffleCCA],
                                   [r.cca_minus_pca,r.cca_minus_shuffle],atol=2e-6)
    curves=table('10','learning_curves')
    for r in table('10','policy_comparison').itertuples():
        g=curves[(curves.likelihood==r.likelihood)&(curves.policy==r.policy)].sort_values('budget')
        assert list(g.budget)==list(range(5))
        assert abs(np.trapezoid(g['mean'],dx=.25)-r.area)<1e-7 and r.regret>=0
    print("Five injected faults detected individually, zero alerts on five clean assertions.")
    print("WP05, WP06 and WP08-10 aggregate checks passed.")


if __name__=='__main__':
    main()
