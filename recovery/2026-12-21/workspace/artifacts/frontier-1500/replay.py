from pathlib import Path
import json,sys,subprocess,math,csv
from forlab.generators.generic_cvrp import generate
p=Path(__file__).parent
old=json.loads((p/'original.json').read_text())
args=[sys.executable,'-m','forlab.cvrp_duel','--size','medium','--seed','101','--n','50']
b=subprocess.check_output(args)
assert b==subprocess.check_output(args)
rows=json.loads(b)['results']; assert [r['seed'] for r in rows]==list(range(101,151))
summary=[]
for r,o in zip(rows,old,strict=True):
 x=generate(r['seed'],'medium'); assert x['n']==120
 assert r['baseline']['routes']==o['routes'] and r['baseline']['objective']==o['objective_value']
 scores=[]
 for k in ('baseline','improved'):
  a=r[k];routes=a['routes'];assert a['feasible'] and len(routes)<=x['num_vehicles'] and sorted(sum(routes,[]))==list(range(1,121))
  assert all(sum(x['demand'][c] for c in t)<=x['capacity'] for t in routes)
  cost=sum(round(math.dist(x['coords'][i],x['coords'][j])) for t in routes for i,j in zip([0]+t,t+[0]));assert cost==a['objective'];scores.append(cost)
 assert scores[1]<=scores[0]; summary.append([r['seed'],*scores])
A,B=[sum(c) for c in list(zip(*summary))[1:]]; print(len(rows),sum(a>b for _,a,b in summary),A,B,round(100*(1-B/A),2))
(p/'routes.json').open('xb').write(b)
with (p/'distances.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['synthetic_seed_120_customers','greedy_distance','improved_distance']);w.writerows(summary)
