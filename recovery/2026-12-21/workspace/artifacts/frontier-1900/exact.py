from forlab.generators.generic_assignment import generate
import numpy as np, csv
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import kron,eye,block_diag
with open('exact.csv','x') as f:
 w=csv.writer(f); w.writerow(['seed','optimum']);
 for s in range(50):
  i=generate(s); m,n=i['m'],i['n']; cost=np.array(i['cost']); res=np.array(i['resource']); cap=i['capacity']
  eq=kron(np.ones((1,m)),eye(n)); use=block_diag([r[None,:] for r in res]); r=milp(cost.ravel(),integrality=1,bounds=Bounds(0,1),constraints=[LinearConstraint(eq,1,1),LinearConstraint(use,-np.inf,cap)],options={'mip_rel_gap':0,'time_limit':8})
  assert r.success and r.mip_gap==0,(s,r.message)
  x=np.rint(r.x).reshape(m,n); assert (x.sum(0)==1).all() and ((res*x).sum(1)<=cap).all() and abs((cost*x).sum()-r.fun)<1e-6
  w.writerow([s,round(r.fun)]);f.flush()
 print('solved',s+1)
