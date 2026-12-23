"""Check original and expanded inventories, legacy boards, immutable inputs and claim links."""
import argparse,sys,re,json,subprocess,hashlib,shutil,tempfile
from pathlib import Path
import pandas as pd
import run_cycle_checks as suite
from check_review_index import path_check,verify_index,verify_dir
base='8a460e1a9b6aa47519c3a215677cb6e35ba0a206'
def git(*a):return subprocess.check_output(['git',*a])
def check(condition,why):
    if not condition:raise ValueError(why)

def validate(old,new,nodes):
    for k in ['matched','raw','current']:
        check(len(new[k])==len(set(new[k])) and set(old[k])<=set(new[k]),'lost or repeated '+k)
    check(new['matched']==old['matched'],'legacy suite changed')
    check(set(new['current'])==set(nodes) and len(nodes)==len(set(nodes)),'current collection mismatch')
    check(set(new['raw'])-set(old['raw'])==set(new['current'])-set(old['current']),'discovery mismatch')

def main(original,expanded):
    if not __debug__:raise RuntimeError('require assertions')
    before=original.read_bytes().splitlines(keepends=True)[0]
    check(hashlib.sha256(before).hexdigest()=='c5640fdeebdd2b587518c6b3cf36d06d11ad801e1bc528d7a361ec28b87d6edd','original nodes')
    log=expanded.read_text()
    old,new=json.loads(before),json.loads(log.splitlines()[0])
    check(not re.search(r'\d+ (skipped|xfailed|xpassed|errors?)\b',log),'unexpected incomplete suite')
    failures=re.findall(r'^FAILED (\S+)',log,re.M)
    check(set(failures)==suite.known and len(failures)==6,'raw failures')
    files=sorted({x.split('::')[0] for x in old['current']}|{str(x) for x in Path('tests').glob('test_*.py')})
    collected=suite.run('-m','pytest','-p','no:cacheprovider','--collect-only','-q',*files)
    nodes=[s for s in collected.splitlines() if '.py::' in s]
    validate(old,new,nodes)
    check([int(x) for x in re.findall(r'(\d+) passed',log)][-2:]==[7,len(nodes)],'suite totals')
    subprocess.run([sys.executable,'-B','src/verify_cycle.py',original],check=True)
    subprocess.run([sys.executable,'-B','src/recheck_extension.py','board'],check=True)
    suite.previous()
    p=Path.cwd()
    board=json.loads(Path('TASK_BOARD.json').read_text())
    prior=git('show',base+':paper2/TASK_BOARD.json')
    check(board['phases_1_4']==json.loads(prior)['phases_1_4'],'historical links')
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        shutil.copytree('reviews',root/'reviews')
        (root/'TASK_BOARD.json').write_bytes(prior)
        verify_index(root,json.loads(prior)['final_review'])
    changed=git('diff','--relative','--name-only','--diff-filter=DMRT',base,'--','.').decode().splitlines()
    check(set(changed)<={'TASK_BOARD.json'},'historical changes')
    for key,f in board['completion_cycle'].items():
        if key=='plan':continue
        d=path_check(p,f).parent
        verify_dir(d)
        e=json.loads((d/'evidence.json').read_text())
        for name,pin in e['modules'].items():check(hashlib.sha256(path_check(p,name).read_bytes()).hexdigest()==pin,'module hash')
        for row in pd.read_csv(d/'claims.csv').itertuples():
            v=e['evidence'][row.key]
            check(v['reviewer_verdict']==row.verdict,'claim mismatch')
            path_check(d,v['output'])
    print('PASS',len(nodes),'current, 7 historical, 6 documented raw failures, all prior boards')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['original','expanded']:p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
