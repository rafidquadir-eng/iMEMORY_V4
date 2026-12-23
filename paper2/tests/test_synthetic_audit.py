"""Adversarial tests with generated records only."""
from dataclasses import replace
import io
import math
import stat
import unittest
from zipfile import ZipFile, ZipInfo
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import synthetic_audit as t

class Checks(unittest.TestCase):
    def test_no_live_entry(self):
        yes=dict.fromkeys(t.PERMISSIONS,True)
        for v in (None,{},False,'yes',dict(yes,extra=True)):
            with self.assertRaises(PermissionError): t.gate('toy',v)
        for mode in ('live','anonymous',None):
            with self.assertRaises(PermissionError): t.gate(mode,yes)
        for k in yes:
            for value in (None,0,1,'true','false',False):
                with self.assertRaises(PermissionError): t.gate('toy',{**yes,k:value})
            with self.assertRaises(PermissionError): t.gate('toy',{n:v for n,v in yes.items() if n!=k})

    def test_integrity(self):
        payload=b'synthetic'
        expected=len(payload),t.digest(payload)
        t.verify_object(expected,payload)
        for modified in (payload[:-1],payload.upper(),payload+b'x'):
            with self.assertRaises(ValueError): t.verify_object(expected,modified)
        self.assertEqual(t.inventory()['unapproved'],1)
        self.assertEqual(t.inventory()['duplicate_bytes'],2)

    def test_unsafe_package(self):
        for name,islink,n in [('../x',0,1),('/x',0,1),('x/../y',0,1),('x',1,1),('x',0,8193),('a:b',0,1)]:
            stream=io.BytesIO()
            with ZipFile(stream,'w') as z:
                info=ZipInfo(name)
                if islink: info.external_attr=stat.S_IFLNK<<16
                z.writestr(info,b'x'*n)
            with self.assertRaises(ValueError): t.archive_checks(stream.getvalue())

    def test_bad_event(self):
        e,r=t.fixture()
        for patch in (dict(day=math.nan),dict(day=math.inf),dict(withdrawn=None),dict(support='False'),dict(treatment=1),dict(unit='1')):
            with self.assertRaises(ValueError): t.validate(e[:-1]+[replace(e[-1],**patch)],r)
        with self.assertRaises(ValueError): t.validate(e+[e[1]],r)
        with self.assertRaises(ValueError): t.validate(e,[])

    def test_bad_run(self):
        e,r=t.fixture()
        for patch in (dict(day=-1),dict(episode=0),dict(unit='1'),dict(passed=None),dict(assay=''),dict(measured='false')):
            with self.assertRaises(ValueError): t.validate(e,r[:-1]+[replace(r[-1],**patch)])
        with self.assertRaises(ValueError): t.validate(e,r+[r[0]])

    def test_tiny_known_cases(self):
        events=[t.Event(1,i,p,d,True,p!='later') for i in (1,2) for p,d in zip(t.VISITS,[0,0,31,79])]
        runs=[t.Run(1,i,'start',0,a,0,True,True) for i in (1,2) for a in 'AB']
        runs+=[t.Run(1,1,'screen',0,'C',0,True,True), t.Run(1,1,'start',0,'B',1,True,True),
               t.Run(1,1,'start',0,'C',0,True,False), t.Run(1,2,'later',31,'C',0,True,True)]
        t.validate(events,runs)
        for model in (t.sqlite_counts,t.oracle):
            counts,dup=model(events,runs)
            self.assertEqual(dup,1)
            self.assertEqual(counts['start','later',tuple('AB'),0],(2,1))
            self.assertEqual(counts['start','later',tuple('AB'),1],(0,0))
            self.assertEqual(counts['start','last',tuple('AB'),1],(2,1))
            self.assertEqual(counts['start','start',tuple('ABC'),0],(0,0))
            self.assertEqual(counts['later','last',tuple('AC'),0],(0,0))
            self.assertEqual(counts['start','start',tuple('AC'),0],(0,0))

    def test_two_engines(self):
        self.assertTrue(t.run()['agreement'])
        e,r=t.fixture()
        self.assertEqual(t.sqlite_counts(e,r), t.oracle(e[::-1],r[::-1]))

if __name__=='__main__': unittest.main()
