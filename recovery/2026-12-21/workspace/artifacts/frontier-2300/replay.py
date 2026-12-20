import json,csv,math
from pathlib import Path
from ortools.graph.python.min_cost_flow import SimpleMinCostFlow
from forlab.generators.generic_netdesign import generate,baseline
d=Path(__file__).parent
rows=json.loads((d/'network.json').read_text())['results'];assert [r['seed'] for r in rows]==list(range(50))
results=[]
for r in rows:
 i=generate(r['seed'],'medium'); assert baseline(i)==r['baseline']; arcs=i['arcs']; b=i['supply']; D=sum(max(x,0) for x in b)
 costs=[]
 for side in ['baseline','candidate']:
  s=r[side];f=s['flow'];assert len(f)==len(arcs) and sorted(s['open'])==[j for j,x in enumerate(f) if x]
  bal=b.copy();cost=0
  for x,a in zip(f,arcs):
   assert type(x)==int and 0<=x<=a['capacity'];bal[a['from']]-=x;bal[a['to']]+=x
   if x:cost+=a['fixed_cost']+x*a['unit_cost']
  assert not any(bal) and cost==s['objective_value'];costs.append(cost)
 m=SimpleMinCostFlow();S=r['scale'];p=r['potentials'];v=sum(x*y for x,y in zip(b,p))
 for j,x in enumerate(b):m.set_node_supply(j,x)
 for a in arcs:
  u=min(a['capacity'],D);w=S*a['unit_cost']+S*a['fixed_cost']//u;l,h=a['from'],a['to'];m.add_arc_with_capacity_and_unit_cost(l,h,u,w);v+=u*min(0,w-p[l]+p[h])
 assert m.solve()==m.OPTIMAL and m.optimal_cost()==v and (v+S-1)//S==r['bound']<=costs[1]<=costs[0]
 results.append([r['seed'],*costs,r['bound'],len(r['baseline']['open']),len(r['candidate']['open'])])
with (d/'network.csv').open('x') as out:
 w=csv.writer(out);w.writerow(['medium_seed','baseline_cost','candidate_cost','lower_bound','baseline_links','candidate_links']);w.writerows(results)
_,a,c,l,n,k=map(sum,zip(*results));print(a,c,l,n,k,100*(a-c)/a,sum(y<x for _,x,y,*rest in results))