import csv,json,sys
from fractions import Fraction as F
from forlab.generators import generic_knapsack as k
out=json.load(sys.stdin); rows=out['results']; assert [r['seed'] for r in rows]==list(range(50)) and out['size']=='medium'
w=csv.writer(sys.stdout); w.writerow(['seed','baseline_profit','candidate_profit','verified_ceiling','unused_profit_at_most'])
a=b=c=wins=0
for i,r in enumerate(rows):
 d=k.generate(i,'medium'); assert r['baseline']==k.baseline(d)
 def check(s):
  ids=s['selected']; assert len(set(ids))==len(ids) and all(type(j)==int and 0<=j<d['n'] for j in ids)
  for row,cap in zip(d['weights'],d['capacities']): assert sum(row[j] for j in ids)<=cap
  v=sum(d['profits'][j] for j in ids); assert v==s['objective_value']; return v
 x,y=map(check,[r['baseline'],r['candidate']]); p=[F(q,r['scale']) for q in r['prices']]; assert len(p)==d['m'] and min(p)>=0
 u=sum(v*q for v,q in zip(d['capacities'],p)); u+=sum(max(0,v-sum(q*row[j] for q,row in zip(p,d['weights']))) for j,v in enumerate(d['profits']))
 z=int(u); assert x<=y<=z==r['bound']; w.writerow([i,x,y,z,z-y]);a+=x;b+=y;c+=z;wins+=y>x
assert [a,b,c]==[out['summary'][s] for s in ['baseline_profit','candidate_profit','bound']]
print(a,b,c,wins,(b/a-1)*100,100*(c-b)/c,file=sys.stderr)
