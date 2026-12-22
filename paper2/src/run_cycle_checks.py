"""From paper2. Inventory raw discovery, verify two historical boards and run current checks."""
import os,subprocess,sys,re,json
from pathlib import Path
from tempfile import TemporaryDirectory
old='reviews/20261222T144608Z/test_checkpoint.py'
known={old+'::test_'+s for s in 'reconcile synthetic_paths pairing_and_calibration design signed_calibration protocol'.split()}
extra='reviews/20261222T202835Z/fault_review.py'
def verify(raw,current,historical,failures):
    if failures!=known or len(historical)!=7 or not known<historical or not historical<=raw:
        raise RuntimeError('unexpected historical or raw discovery drift')
    if (raw-historical)-current or current&historical or not any(n.startswith(extra+'::') for n in current):
        raise RuntimeError('missing or misassigned tests')

def run(*args,raw=False):
    p=subprocess.run([sys.executable,'-B',*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if p.returncode!=int(raw) or re.search(r'\d+ (skipped|xfailed|xpassed|errors?)\b',p.stdout):
        print(p.stdout)
        raise RuntimeError('suite failed or skipped checks')
    return p.stdout

def previous():
    pin='8b0a92a816164df15ebead6a2cb67bd2180aecde'
    from check_review_index import verify_index
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        import shutil
        shutil.copytree('reviews',root/'reviews')
        data=subprocess.check_output(['git','show',pin+':paper2/TASK_BOARD.json'])
        (root/'TASK_BOARD.json').write_bytes(data)
        verify_index(root,json.loads(data)['final_review'])

def main():
    if not __debug__:raise RuntimeError('assertions required')
    os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONDONTWRITEBYTECODE='1')
    args=['-m','pytest','-q','-p','no:cacheprovider','--tb=no']
    collect=lambda *a:{s for s in run(*args,'--collect-only',*a).splitlines() if '::' in s and '.py::' in s}
    raw=collect()
    hist=collect(old)
    files=sorted({n.split('::')[0] for n in raw-hist}|{extra})
    current=collect(*files)
    print(json.dumps(dict(raw=sorted(raw),matched=sorted(hist),current=sorted(current))))
    bad=run(*args,raw=True)
    print(bad)
    verify(raw,current,hist,set(re.findall('^FAILED (\\S+)',bad,re.M)))
    previous()
    print(run('reviews/20261222T215154Z/historical.py'))
    print(run(*args,*files))
    print(run('src/check_review_index.py',json.loads(Path('TASK_BOARD.json').read_text())['final_review']))
if __name__=='__main__':main()
