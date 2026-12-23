"""Recompute public headline arithmetic, verify lock chronology and fail on drift."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from check_review_index import verify_index,verify_dir
from intervention_models import validate,REV
from verify_completion import check

def compare(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)

def rate(model,reference):
    return None if reference<=0 else 1-model/reference

def run():
    root=Path.cwd()
    board=json.loads(Path('TASK_BOARD.json').read_text())
    verify_index(root,board['final_review'])
    keys=board['completion_cycle']
    check(hashlib.sha256(Path(keys['plan']).read_bytes()).hexdigest()=='474431ee023ae76987b9ec893cf9a6be8cdb5915b9ba8be4dcfebde5fc409bd6','plan')
    validate(REV)
    def folder(k):return Path(keys[k]).parent
    def git(*args):return subprocess.check_output(['git',*args])
    for k in keys:
        if k=='plan':continue
        d=folder(k)
        verify_dir(d)
        e=json.loads((d/'evidence.json').read_text())
        for rel,pin in e['modules'].items():
            check(hashlib.sha256(Path(rel).read_bytes()).hexdigest()==pin,'software drift')
    for design,result,rev in [('registration','forecast',REV),('wind_registration','extensions','2498b0b9cdc2fc47020ee31e33be225669afe48c')]:
        protocol=next(folder(design).glob('*protocol.json'))
        check(git('show',rev+':paper2/'+str(protocol))==protocol.read_bytes(),'lock drift')
        previous=json.loads((folder(result)/'evidence.json').read_text())['source_revision']
        git('merge-base','--is-ancestor',rev,previous)
        check(not git('ls-tree',rev,'--',str(folder(result))),'results predate registration')
    def tab(k,file):return pd.read_csv(folder(k)/(file+'.csv'),keep_default_na=False,na_values=['NA'])
    a=tab('audit','library_reconciliation')
    check(a.rows.sum()==168 and a.mismatch.sum()==24 and a.final32.sum()==23,'library')
    z=tab('audit','immune_mse')
    for k in ['familiar','double','alternative']:compare(100*(1-z[k]/z.zero),z[k+'_pct'])
    a=tab('forecast','crosscheck')
    compare(a.mse-a.selected,a.delta)
    compare(1-a.mse/a.selected,a.relative)
    compare(a.valid-a.direct,a.downstream)
    compare(a.mse.iloc[0],a.mse.iloc[1:].mean())
    f=tab('forecast','forecast')
    for mode,v in f.groupby('task'):
        b=v[v.model=='selected'].mse.item()
        compare(v.mse-b,v.delta)
        compare(1-v.mse/b,v.relative)
    compare(f.query('task=="identity" and model=="graph"').mse.item(),a.mse.iloc[0])
    graph=tab('extensions','graph_calibration')
    check(graph.shape[0]==13 and graph.draws.sum()==1300 and (graph.case=='null').sum()==1,'stress')
    for k,file,groups in [('audit','acquisition_curves',['noise','method']),('extensions','wind_curve',['policy'])]:
        c=tab(k,file).sort_values('cost')
        s=tab(k,'policy_risk' if k=='audit' else 'wind_policy').set_index(groups)
        for key,v in c.groupby(groups[0] if len(groups)==1 else groups):
            compare(v.cost,np.arange(len(v)))
            compare(np.trapezoid(v.mse)/(len(v)-1),s.loc[key,'area'])
    q=tab('extensions','view_ablation')
    compare(q.macro_ap-q.minus_structure,q.groupby('source').macro_ap.transform('first'))
    check((tab('extensions','parity').max_abs<=1e-9).all(),'component drift')
    print('PASS lock ancestry, aggregate reconciliation, integrity and board')

if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
