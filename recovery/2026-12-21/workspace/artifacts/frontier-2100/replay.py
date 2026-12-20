import sys, subprocess, json, csv, time, pathlib
from forlab.generators.generic_maxcut import generate,baseline
out=pathlib.Path(__file__).parent
rows=[]
for seed in range(50):
    inst=generate(seed,'large'); edges=inst['edges']; n=inst['n']; assert n==800
    t=time.monotonic(); r=json.loads(subprocess.check_output([sys.executable,'-m','forlab.cut_duel','--size','large','--seed',str(seed)])); elapsed=time.monotonic()-t
    assert r['seed']==seed and r['baseline']==baseline(inst)
    for label in ('baseline','candidate'):
        s=r[label]['side']; assert len(s)==n and all(type(x)==int and x in (0,1) for x in s)
        assert sum(w*(s[u]^s[v]) for u,v,w in edges)==r[label]['objective_value']
    incident=[[] for _ in s]
    for u,v,w in edges:
        incident[u].append((v,w));incident[v].append((u,w))
    def delta(i,exclude=-1):return sum(w*(1-2*(s[i]^s[j])) for j,w in incident[i] if j!=exclude)
    assert max(delta(i) for i in range(n))<=0 and max(delta(i,j)+delta(j,i) for i,j,_ in edges)<=0
    a,b=[r[l]['objective_value'] for l in ('baseline','candidate')]; assert b>=a
    rows.append((seed,n,len(edges),a,b,b-a,round(elapsed,4)))
with (out/'cuts.csv').open('x') as f:
    writer=csv.writer(f);writer.writerow(['seed','nodes','edges','single_flip','pairs_and_restarts','gain','cli_seconds']);writer.writerows(rows)
a,b=[sum(row[i] for row in rows) for i in (3,4)];print(len(rows),sum(row[5]>0 for row in rows),a,b,100*(b-a)/a,max(row[-1] for row in rows),rows[0])
