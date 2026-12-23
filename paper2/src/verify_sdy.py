"""Require exact collection accounting and verify the new public chain from paper2."""
import csv,hashlib,json,sys,subprocess,re,tempfile,shutil
from pathlib import Path
from check_review_index import verify_index,verify_dir,path_check
from verify_completion import check,validate,git
from run_cycle_checks import known,run
PIN='31a682080ebc425ec0e254b837e8de23e6e37a68'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inventory(text):
    rows=json.loads(text.splitlines()[0])
    for names in rows.values():check(len(names)==len(set(names)),'duplicate')
    failed=re.findall(r'^FAILED (\S+)',text,re.M)
    check(len(failed)==6 and set(failed)==known,'failure names')
    check(not re.search(r'\d+ (skipped|xfailed|xpassed|errors?)\b',text),'unexpected incomplete execution')
    check(list(map(int,re.findall(r'(\d+) passed',text)))==[len(rows['raw'])-6,7,len(rows['current'])],'execution counts')
    return rows

def verify(base,live):
    old=inventory(base)
    check(hashlib.sha256(base.splitlines(keepends=True)[0].encode()).hexdigest()=='01b05c2a894b2c2193a84c7f6dce6733488366a66c882fec74ceaf88a5dd1760','71-node pin')
    new=inventory(live)
    validate(old,new,new['current'])
    check(set(new['current'])-set(old['current']),'no additions')
    return new

def audit(root,board):
    verify_index(root,board['final_review'])
    entries=board['sdy997_cycle']
    check(digest(path_check(root,entries['plan']))=='0cecf7ac7f3a76b45e5fb95550589e8fe3db37ea30069825351f91e7b15d4ffe','plan')
    for key,rel in entries.items():
        if key=='plan':continue
        d=path_check(root,rel).parent
        verify_dir(d)
        e=json.loads((d/'evidence.json').read_text())
        for rev in [e['source_revision'],e['protocol_revision']]:
            if rev:
                check(re.fullmatch('[0-9a-f]{40}',rev),'revision')
                git('merge-base','--is-ancestor',rev,e['source_revision'])
                git('merge-base','--is-ancestor',rev,'HEAD')
        for file,h in e['modules'].items():check(digest(path_check(root,file))==h,'module')
        for prior in e['supporting_checkpoints']:path_check(root,prior)
        with (d/'claims.csv').open() as f:claims=list(csv.DictReader(f))
        check(len(claims)==len({r['key'] for r in claims})==len(e['evidence']),'claim keys')
        for row in claims:
            v=e['evidence'][row['key']]
            check(v['reviewer_verdict']==row['verdict'] and v['comparator']==row['comparator'],'verdict')
            path_check(d,v['output'])
    return len(entries)-1

def main(base,live):
    if not __debug__:raise RuntimeError('assertions required')
    new=verify(base.read_text(),live.read_text())
    root=Path.cwd()
    lines=run('-m','pytest','-q','-p','no:cacheprovider','--collect-only').splitlines()
    raw=[s for s in lines if '.py::' in s]
    check(sorted(raw)==new['raw'],'raw collection differs')
    prior=json.loads(git('show',PIN+':paper2/TASK_BOARD.json'))
    board=json.loads(Path('TASK_BOARD.json').read_text())
    for key in ['completion_cycle','phases_1_4']:check(prior[key]==board[key],'historical drift')
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)
        shutil.copytree(root/'reviews',p/'reviews')
        (p/'TASK_BOARD.json').write_text(json.dumps(prior))
        verify_index(p,prior['final_review'])
    print(len(new['current']),'live nodes, prior 71 retained, verified checkpoints',audit(root,board))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
