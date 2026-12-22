"""Replay the unmodified historical index and suite with their matching board."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys
pin='57ee39e0c7d200e2bcbeb8ca8951c3bd6e0c2ac2'
def git(*args):return subprocess.check_output(['git',*args])
def main():
    assert Path('BASELINE.sha256').is_file()
    git('merge-base','--is-ancestor',pin,'HEAD')
    with TemporaryDirectory() as name:
        old=Path(name)
        for f in git('ls-tree','-r','--name-only',pin,'--','.').decode().splitlines():
            source=Path(f)
            assert source.is_file() and not source.is_symlink()
            data=git('show',pin+':paper2/'+f)
            if f!='TASK_BOARD.json':assert source.read_bytes()==data,f
            target=old/f
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
        subprocess.run([sys.executable,'-B','src/check_review_index.py','reviews/20261222T144608Z/INDEX.csv'],cwd=old,check=True)
        subprocess.run([sys.executable,'-B','-m','pytest','-p','no:cacheprovider','-q','reviews/20261222T144608Z/test_checkpoint.py'],cwd=old,check=True)
if __name__=='__main__':main()
