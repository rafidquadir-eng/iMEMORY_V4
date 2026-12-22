"""Verify fixed suite inventory, current exports and aggregate arithmetic. Run in paper2."""
import sys,json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from check_review_index import verify_index,path_check

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory(d):
    added={'test_prediction','test_cycle','test_challenges','test_controls','test_inventory'}
    current=set(d['current'])
    initial={s for s in current if Path(s.split('::')[0]).stem not in added}
    h=hashlib.sha256(('\n'.join(sorted(initial))+'\n').encode()).hexdigest()
    if h!='1717bf1fd173e66f328a2cb588910baed0db62dc3b4cbf8884ddb2bbcd841c06':
        raise ValueError('original collection changed')
    assert len(current-initial)==12 and len(d['matched'])==7

def main():
    p=Path.cwd()
    inventory(json.loads(Path(sys.argv[1]).read_text().splitlines()[0]))
    board=json.loads(Path('TASK_BOARD.json').read_text())
    verify_index(p,board['final_review'])
    for key,value in board['phases_1_4'].items():
        if key=='plan':continue
        d=path_check(p,value).parent
        e=json.loads((d/'evidence.json').read_text())
        for f,h in e['modules'].items():assert sha(path_check(p,f))==h
        for row in pd.read_csv(d/'claims.csv').itertuples():
            claim=e['evidence'][row.key]
            assert row.verdict==claim['reviewer_verdict']
            path_check(d,claim['output'])
    d=Path(board['phases_1_4']['controls']).parent
    risk=pd.read_csv(d/'policy_risk.csv')
    curves=pd.read_csv(d/'acquisition_curves.csv')
    for v,t in curves.groupby('variance'):
        areas=t.pivot(index='method',columns='cost',values='mse')
        estimate=areas.values@np.array([1,2,2,2,1])/8
        ref=risk[risk.variance==v].set_index('method').loc[areas.index]
        np.testing.assert_allclose(estimate,ref.area,atol=1e-12,rtol=0)
        np.testing.assert_allclose(estimate-estimate[areas.index.get_loc('random')],ref.minus_random,atol=1e-12,rtol=0)
    paths=pd.read_csv('reviews/20261222T202544Z/reachability.csv')
    assert len(paths)==44 and np.array_equal(paths.path_fraction>0,paths.actuator.isin(['red','green','blue','pol_1','pol_2']))
    tails=pd.read_csv(d/'pairing_nulls.csv').lower_tail
    np.testing.assert_allclose(tails*2001,[186,1928],rtol=0,atol=1e-8)
    print('Original nodes, linked claims, modules, masks, risks and permutation counts passed')
if __name__=='__main__':main()
