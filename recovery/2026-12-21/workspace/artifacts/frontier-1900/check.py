import csv,json,math
from fractions import Fraction
from forlab.generators.generic_assignment import generate
b=json.load(open('control.json'));d=json.load(open('bench.json')); ex={int(r['seed']):int(r['optimum']) for r in csv.DictReader(open('exact.csv'))};rows=d['results'];assert [r['seed'] for r in rows]==list(range(50));print(d['summary']);n=0
with open('assignment.csv','x') as f:
 w=csv.writer(f);w.writerow(['seed','jobs','greedy','price_guided','lower_bound','independent_milp','certified_by_prices']);
 for s,r in enumerate(rows):
  i=generate(s); C=i['cost'];R=i['resource'];cap=i['capacity'];n+=i['n'];assert r['baseline']['assignment']==b[s]['assignment']; p=[Fraction(v,r['scale']) for v in r['prices']];assert min(p)>=0 and len(p)==len(cap)
  lb=math.ceil(sum(min(c+q*u for c,q,u in zip(cs,p,rs)) for cs,rs in zip(zip(*C),zip(*R)))-sum(q*c for q,c in zip(p,cap)))
  for side in ('baseline','challenger'):
   a=r[side]['assignment'];loads=[0]*len(cap);cost=0;assert len(a)==i['n']
   for j,k in enumerate(a):
    assert type(k)==int and 0<=k<len(cap);loads[k]+=R[k][j];cost+=C[k][j]
   assert all(x<=y for x,y in zip(loads,cap)) and cost==r[side]['cost']
  assert lb==r['bound']<=ex[s]<=cost<=b[s]['objective_value'] and (cost==lb)==(r['status']=='proven_optimal');w.writerow([s,len(a),b[s]['objective_value'],cost,lb,ex[s],cost==lb])
print(n,sum(ex.values()),sum(r['challenger']['cost']==ex[s] for s,r in enumerate(rows)),sum(r['saving']>0 for r in rows))