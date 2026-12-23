"""Concealed challenges are for workflow QA, no biological or participant input."""
import json,random,sys,time
from pathlib import Path
def cases():
    r=random.Random(2507)
    clean=dict(authorized=True,observed=True,measured=2,positive=1,
               available=0,index=0,train=['t'],test=['q'],claim=.5,status='development')
    changes=[dict(authorized='false'),dict(observed=False),dict(positive=3),
             dict(available=1),dict(test=['t']),dict(claim=.7),dict(status='validated'),
             dict(measured=0),dict(train=['t','q']),dict(authorized=None)]
    rows=[clean|change for change in changes]+[clean|dict(available=-i) for i in range(5)]
    r.shuffle(rows)
    return rows
def accept(a):
    return (a['authorized'] is True and a['observed'] is True and 0<=a['positive']<=a['measured']
        and a['measured']>0 and a['available']<=a['index'] and set(a['test']).isdisjoint(a['train'])
        and a['claim']==a['positive']/a['measured'] and a['status']=='development')
if __name__=='__main__':
    print(json.dumps(cases(),separators=(',',':')))
