import csv,json,sys,subprocess
from pathlib import Path
from collections import defaultdict
from forlab.generators import generic_jobshop as g
p=Path(__file__).parent
old={}
exec(subprocess.check_output(['git','show','16967bb:forlab/generators/generic_jobshop.py']), old)
def verify(jobs,starts):
    busy=defaultdict(set)
    for job,times in zip(jobs,starts,strict=True):
        done=0
        for (m,d),s in zip(job,times,strict=True):
            assert type(s) is int and done<=s
            done=s+d
            slots=range(s,done)
            assert busy[m].isdisjoint(slots)
            busy[m].update(slots)
    return 1+max(map(max,busy.values()))
rows=[]
for row in json.load(open(sys.argv[1]))['results']:
    i=row['seed']; inst=old['generate'](i,'medium'); jobs=inst['jobs']; a=verify(jobs,old['baseline'](inst)['starts']); b=verify(jobs,row['optimized_starts'])
    assert a==row['baseline_makespan'] and b==row['optimized_makespan'] and b<=a
    rows.append((i,sum(map(len,jobs)),a,b,a-b))
assert len(rows)==len(set(r[0] for r in rows))==50
_,n,a,b,s=map(sum,zip(*rows)); print(n,a,b,s,100*s/a,sum(r[-1]>0 for r in rows),max(rows,key=lambda r:r[-1]))
with (p/'jobshop.csv').open('x') as f:
    w=csv.writer(f); w.writerow(('seed','operations','baseline_finish','optimized_finish','time_saved'));w.writerows(rows)
