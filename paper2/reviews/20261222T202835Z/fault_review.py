"""One synthetic checklist exercise with a fixed assisted verdict."""
import time
cases="""a/b 0 XY ok ridge+gate mse
a/c 1 XY ok ridge+gate mse
a/b -2 XY ok ridge mse
b/c 0 XY ok ridge+gate mse
b/b 0 XY ok ridge+gate mse
c/d -2 XY ok ridge+gate mse
a/d 0 XY ok ridge+gate ms
d/e 0 XY ok ridge+gate mse
d/f -1 YX ok ridge+gate mse
h/j -5 XY ok ridge+gate mse
v/r 0 XY stale ridge+gate mse
m/f 0 XY ok ridge+gate mse""".splitlines()

def test_review():
    truth={2,3,5,7,9,11}
    assisted={2,3,5,7,9,11}
    flagged=set()
    start=time.perf_counter()
    for i,row in enumerate(cases,1):
        split,day,views,source,models,metric=row.split()
        if (len(set(split.split('/')))!=2 or int(day)>0 or views!='XY' or source!='ok'
            or set(models.split('+'))!={'ridge','gate'} or metric!='mse'):
            flagged.add(i)
    elapsed=time.perf_counter()-start
    for selected in [flagged,assisted]:
        assert len(selected-truth)==0 and len(truth-selected)==0
    print('deterministic seconds',elapsed)
if __name__=='__main__':test_review()
