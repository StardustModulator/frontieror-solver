from pathlib import Path
import csv,json,sys
import numpy as np
from forlab.generators.generic_pmedian import generate,baseline
root=Path(__file__).parent
r=json.loads((root/'results.json').read_text())
rows=r['results']; assert [row['seed'] for row in rows]==list(range(1,51))
out=[]
for row in rows:
    i=generate(row['seed'],'medium'); assert baseline(i)==row['baseline']
    x=np.array(i['coords']); d=np.rint(np.linalg.norm(x[:,None]-x,axis=2)).astype(int); w=np.array(i['demand']); n,p=i['n'],i['p']
    for k in ['baseline','improved']:
        s=row[k]; m=s['medians']; a=s['assign']; cost=s['objective_value']
        assert len(m)==len(set(m))==p and set(m)<=set(range(n)) and len(a)==n and set(a)<=set(m)
        assert np.array_equal(d[np.arange(n),a],d[:,m].min(axis=1)) and w@d[np.arange(n),a]==cost
    orig=row['baseline']['objective_value']; assert cost<=orig
    other=sorted(set(range(n))-set(m)); checks=0
    for old in m:
        fixed=d[:,[v for v in m if v!=old]].min(axis=1)
        assert (w@np.minimum(fixed[:,None],d[:,other])).min()>=cost
        checks+=len(other)
    out.append([row['seed'],n,p,orig,cost,orig-cost,checks,' '.join(map(str,m))])
with (root/'placement.csv').open('x') as f:
    c=csv.writer(f); c.writerow(['seed','demand_points','facilities','greedy_cost','optimized_cost','saved','alternative_swaps_checked','chosen_sites']); c.writerows(out)
b,t=sum(z[3] for z in out),sum(z[4] for z in out);print(b,t,100*(b-t)/b,'wins',sum(z[5]>0 for z in out),'ties',sum(z[5]==0 for z in out),'points',sum(z[1] for z in out),'checks',sum(z[6] for z in out))
