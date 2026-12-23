"""Regenerate the plan-era regression log in an isolated paper2 tree."""
import argparse,hashlib,os,subprocess,sys
from pathlib import Path

PIN='363459383888190b7d917e36eb55078a7fbda5d3'
def run(dest):
    dest=dest.resolve()
    dest.mkdir(mode=0o700)
    root=dest/'paper2'
    def git(*args):return subprocess.check_output(['git',*args])
    git('merge-base','--is-ancestor',PIN,'HEAD')
    index=git('ls-tree','-rz',PIN,'--','.').decode().split('\0')
    for item in index:
        if not item:continue
        meta,name=item.split('\t',1)
        mode,kind,sha=meta.split()
        path=root/name
        if mode not in ('100644','100755') or kind!='blob' or not path.resolve().is_relative_to(root):
            raise ValueError('unexpected tree entry')
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(git('cat-file','blob',sha))
    if hashlib.sha256((root/'PAPER2_PHASES_1_4_COMPLETION_PLAN.md').read_bytes()).hexdigest()!='474431ee023ae76987b9ec893cf9a6be8cdb5915b9ba8be4dcfebde5fc409bd6':
        raise ValueError('plan')
    env=dict(os.environ,GIT_DIR=git('rev-parse','--absolute-git-dir').decode().strip(),GIT_WORK_TREE=str(dest),
             PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    with (dest/'baseline.log').open('xb') as f:
        subprocess.run([sys.executable,'-B','src/run_cycle_checks.py'],cwd=root,env=env,stdout=f,check=True)
    print('Isolated original inventory generated')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    run(p.parse_args().destination)
