"""Synthetic, no provider inputs. Offline: python3 -I -B test_score_blind.py"""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MODULE = Path(__file__).resolve().with_name("score_blind.py")
if not MODULE.is_file():
    MODULE=MODULE.parent.parent/"src"/"score_blind.py"

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def packet(d):
    d.mkdir(mode=0o700)
    (d/"plan.json").write_text(json.dumps(dict(scope="synthetic", seed=42, train=2, test=12,
        features=2, outputs=2, contrast="ridge_minus_mean", metric="masked_mse", alpha=1)))
    (d/"train.csv").write_text("slot,x0,x1,y0,y1\nT000000,-1,2,0,2\nT000001,1,2,2,4\n")
    (d/"queries.csv").write_text("slot,x0,x1\n"+"".join(
        f"Q{i:06},{[1.5,0,-1.5][i%3]},2\n" for i in range(12)))

def seal(o,b):
    (o/"approved.json").write_text(json.dumps(dict(
        manifest=digest(b/"manifest.json"),index=digest(o/"index.csv"),labels=digest(o/"labels.csv"),
        eligible=True,isolated=True,network_disabled=True)))

def mock_owner(o,b):
    o.mkdir(mode=0o700)
    keys=[f"Q{i:06}" for i in range(12)]
    (o/"index.csv").write_text("slot\n"+"\n".join(keys)+"\n")
    vals=["2,,1,0","1,5,1,1","1,2,1,1"]
    (o/"labels.csv").write_text("slot,y0,y1,m0,m1\n"+"".join(
        f"{k},{vals[i%3]}\n" for i,k in enumerate(keys)))
    seal(o,b)

class Checks(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.s,self.b,self.o=(root/n for n in ("source","bundle","owner"))
        packet(self.s)
    def call(self,*args):
        p=subprocess.run([sys.executable,"-I","-B",MODULE,*args],capture_output=True,timeout=15)
        self.assertTrue((p.returncode,p.stdout,p.stderr) in [(0,b"OK\n",b""),(1,b"REJECT\n",b"")],
                      msg="unsafe output")
        return p.returncode
    def ready(self):
        self.assertEqual(self.call("prepare_development",self.s,self.b),0)
        self.assertEqual(self.call("predict_frozen",self.b),0)
        mock_owner(self.o,self.b)
    def score(self):
        return self.call("score_blind",self.b,self.o)
    def test_expected(self):
        self.ready()
        self.assertEqual(self.call("check_commitment",self.b,self.o),0)
        self.assertFalse((self.o/"ATTEMPT").exists())
        self.assertEqual(self.score(),0)
        z=json.loads((self.o/"aggregate.json").read_text())
        self.assertEqual((z["assignments"],z["measured"]),(12,20))
        for key,val in (("ridge",5/6),("mean",7/6),("delta",-1/3)):
            self.assertAlmostEqual(z[key],val)
        self.assertEqual(self.score(),1)
    def test_race(self):
        self.ready()
        with cf.ThreadPoolExecutor(2) as pool:
            self.assertEqual(sorted(pool.map(lambda i:self.score(),range(2))),[0,1])
    def test_inputs(self):
        q=self.s/"queries.csv"
        raw=q.read_text()
        a=raw.splitlines(True)
        for bad in (raw.replace('x1','y1'),raw.replace('1.5','NaN'),raw.replace('1.5','1e99'),
                    ''.join(a[:-1]),raw+a[-1],raw.replace('Q000001','Q000000'),
                    ''.join(a[:1]+a[2:3]+a[1:2]+a[3:]),raw.replace('Q000000','T000000')):
            q.write_text(bad)
            self.assertEqual(self.call("prepare_development",self.s,self.b),1)
            self.assertFalse(self.b.exists())
        q.write_text(raw)
        p=self.s/"plan.json"
        p.write_text(p.read_text().replace('42','43'))
        self.assertEqual(self.call("prepare_development",self.s,self.b),1)
    def test_commit(self):
        self.ready()
        for p in [*self.b.iterdir(),self.o/"index.csv",self.o/"approved.json"]:
            raw=p.read_bytes()
            p.write_bytes(raw+b'!')
            self.assertEqual(self.score(),1)
            self.assertFalse((self.o/"ATTEMPT").exists())
            p.write_bytes(raw)
        q=self.o/"index.csv"
        q.write_text(q.read_text().replace("Q000001","Q000002"))
        seal(self.o,self.b)
        self.assertEqual(self.score(),1)
        self.assertFalse((self.o/"ATTEMPT").exists())
    def test_failed_open(self):
        self.ready()
        y=self.o/"labels.csv"
        raw=y.read_bytes()
        y.write_bytes(raw+b"unprintable")
        self.assertEqual(self.score(),1)
        self.assertTrue(all((self.o/k).is_file() for k in ["ATTEMPT","FAILED"]))
        y.write_bytes(raw)
        self.assertEqual(self.score(),1)
        self.assertFalse((self.o/"aggregate.json").exists())
    def test_bad_masked_labels(self):
        self.ready()
        for j,repl in enumerate(("True,,1,0","0,,0,0","2,1,1,0","2,,1,1","NaN,,1,0","2,,1,2","2,,1,False")):
            self.o=self.o.parent/f"fault{j}"
            mock_owner(self.o,self.b)
            f=self.o/"labels.csv"
            f.write_text(f.read_text().replace("2,,1,0",repl))
            seal(self.o,self.b)
            self.assertEqual(self.score(),1)
            self.assertTrue((self.o/"FAILED").exists())
    def test_symlink(self):
        self.ready()
        p=self.o/"index.csv"
        p.rename(self.o.parent/"link")
        p.symlink_to(self.o.parent/"link")
        self.assertEqual(self.score(),1)
        self.assertFalse((self.o/"ATTEMPT").exists())


    def test_frozen_and_fresh_copy(self):
        import shutil
        self.ready()
        copy=self.b.parent/"copy"
        shutil.copytree(self.b,copy)
        self.assertEqual(self.call("check_commitment",copy,self.o),0)
        self.assertEqual(self.call("predict_frozen",copy),1)
        self.assertEqual(self.call("prepare_development",self.s,copy),1)
        p=copy/"predictions.csv"
        rows=p.read_bytes().splitlines(True)
        for bad in (rows[:-1],rows+[rows[-1]],rows[:1]+rows[2:3]+rows[1:2]+rows[3:],
                    [rows[0].replace(b"mean0",b"ridge1")]+rows[1:]):
            p.write_bytes(b"".join(bad))
            self.assertEqual(self.call("check_commitment",copy,self.o),1)
        seal(self.o,copy)
        self.assertEqual(self.call("check_commitment",copy,self.o),1)
    def test_receipt(self):
        self.ready()
        p=self.o/"approved.json"
        receipt=json.loads(p.read_bytes())
        for flag in ("eligible","isolated","network_disabled"):
            for item in (False,"True",1,None):
                p.write_text(json.dumps(dict(receipt,**{flag:item})))
                self.assertEqual(self.score(),1)
                self.assertFalse((self.o/"ATTEMPT").exists())
        self.assertEqual(len((self.o/"events.jsonl").read_text().splitlines()),12)
    def test_preflight_barrier(self):
        self.ready()
        code="""import runpy,sys
from pathlib import Path
src,b,o=map(Path,sys.argv[1:])
hits=[]
def audit(event,args):
    if event=='open' and str(args[0])==str(o/'labels.csv'):
        hits.append((o/'ATTEMPT').is_file())
sys.addaudithook(audit)
fn=runpy.run_path(str(src))
fn['check_commitment'](b,o)
assert hits==[]
p=o/'index.csv'
raw=p.read_bytes()
p.write_bytes(raw+b'!')
try:fn['score_blind'](b,o)
except ValueError:pass
else:raise AssertionError()
assert hits==[] and not (o/'ATTEMPT').exists()
p.write_bytes(raw)
fn['score_blind'](b,o)
assert hits==[True]
"""
        p=subprocess.run([sys.executable,"-I","-B","-c",code,MODULE,self.b,self.o],
                         capture_output=True,timeout=15)
        self.assertTrue(p.returncode==0 and not p.stdout and not p.stderr)
    def test_order_after_open(self):
        self.ready()
        p=self.o/"labels.csv"
        rows=p.read_bytes().splitlines(True)
        p.write_bytes(b"".join(rows[:1]+rows[2:3]+rows[1:2]+rows[3:]))
        seal(self.o,self.b)
        self.assertEqual(self.score(),1)
        self.assertTrue((self.o/"FAILED").exists())

if __name__=="__main__":
    unittest.main()
