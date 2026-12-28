import time
t0 = time.monotonic()
now = time.monotonic

import argparse
import json
import math
import mmap
import os
import random
import tempfile
import threading
from functools import lru_cache

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"


class Matrix:
    """Keep only a window of rows in RAM when the input is large."""
    def __init__(self, path):
        with open(path, 'rb') as f:
            self.data = m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        start = m.find(b'[', m.find(b'"distance_matrix"'))
        i = start + 1
        self.rows = []
        while True:
            j = m.find(b']', i)
            a = m.find(b'[', i, j)
            if a < 0:
                break
            self.rows.append((a, j + 1))
            i = j + 1
        self.meta = json.loads(m[:start] + b'[]' + m[j+1:])
        self.get = lru_cache(maxsize=max(2, 31000000 // len(self.rows)))(self.load)

    def load(self, i):
        a, b = self.rows[i]
        from array import array
        return array('q',json.loads(self.data[a:b]))

    def __getitem__(self, i):
        return self.get(i)


class Problem:
    def __init__(self, path):
        if os.path.getsize(path) > 14000000:
            self.d = Matrix(path)
            a = self.d.meta
        else:
            with open(path, 'rb') as f:
                a = json.load(f)
            self.d = a.pop('distance_matrix')
        self.n = n = a['num_customers']
        self.C = a['vehicle_capacity']
        self.nodes = range(1, n+1)
        rows = [a['depot']] + sorted(a['customers'], key=lambda r:r['id'])
        self.xy = [(r['x'],r['y']) for r in rows]
        self.q = [0] + [r['delivery_demand'] for r in rows[1:]] + [r['pickup_demand'] for r in rows[1:]]
        self.loc = list(range(n+1))+list(self.nodes)
        self.duration = a.get('max_route_time') or 0
        self.service = a.get('service_time') or 0

    def profile(self):
        n,C = self.n,max(1,self.C)
        d,p = self.q[1:n+1],self.q[n+1:]
        self.avg = (sum(d)+sum(p))/(2*n*C)
        self.peak = max(self.q)/C
        self.min_routes = max(1,*((sum(v)+C-1)//C for v in (d,p)),
                              *(sum(x*2>C for x in v) for v in (d,p)))
        self.length = n/self.min_routes
        self.maxlen = 0
        for values in (d,p):
            total = 0
            for v in sorted(values):
                total += v
                if total>C:
                    break
                self.maxlen += 1
        self.horizon = self.length
        if self.duration and self.service:
            self.horizon = min(self.length,max(1,(self.duration-2*sum(self.d[0])/n)/self.service))

        self.long=(self.length>2.85 or
                   (self.length>2.45 and self.peak<.75 and self.avg<.38))
        self.window=max(5,min(12,int(4+self.horizon*.65)))

    def expand(self, r):
        return tuple(v for i in r for v in (i,i+self.n))

    def cost(self, r):
        d,loc = self.d,self.loc
        s = a = 0
        for x in r:
            b = loc[x]
            s += d[a][b]
            a = b
        return s+d[a][0]

    def feasible(self, r):
        q,n = self.q,self.n
        load = sum(q[x] for x in r if x<=n)
        if load>self.C:
            return False
        prev = 0
        for x in r:
            if x<=n:
                if prev==x+n:
                    return False
                load -= q[x]
            else:
                load += q[x]
                if load>self.C:
                    return False
            prev=x
        return True


def replay(b, plan, singleton=False):
    """Independent, integer event-by-event simulation. Input excludes depots."""
    n,cap = b.n,b.C
    seen = bytearray(2*n+1)
    routes,details = [],[]
    value = 0
    for r in plan:
        if not r:
            raise ValueError('empty route')
        delivery = sum(b.q[v] for v in r if 1<=v<=n)
        pickup = 0
        if delivery>cap:
            raise ValueError('initial overload')
        rr = [0,*r,0]
        prior = last = 0
        dr = []
        for v in rr:
            if type(v)!=int or not 0<=v<=2*n:
                raise ValueError('node')
            i = v if v<=n else v-n
            if v:
                if seen[v] or prior==n+v:
                    raise ValueError('invalid visit')
                seen[v]=1
            if singleton:
                # Symmetric input with zero diagonal.
                if i!=last:
                    value += b.d[0][i or last]
            else:
                value += b.d[last][i]
            sub = b.q[v] if v<=n else 0
            add = b.q[v] if v>n else 0
            delivery -= sub
            pickup += add
            if delivery<0 or pickup<0 or delivery+pickup>cap:
                raise ValueError('capacity')
            dr.append(dict(node_id=v,customer_id=i,entity_type='depot' if not v else
                           'linehaul' if v<=n else 'backhaul',delivery=sub,pickup=add))
            last,prior=i,v
        if delivery:
            raise ValueError('undelivered')
        routes.append(rr)
        details.append(dr)
    if sum(seen)!=2*n:
        raise ValueError('missing service')
    return dict(routes=routes,routes_detailed=details,objective_value=value)


def write(path,data):
    with open(path+'.tmp','w') as f:
        json.dump(data,f,allow_nan=False,separators=(',',':'))
    os.replace(path+'.tmp',path)


def read(path, limit):
    try:
        with open(path,'rb') as f:
            if os.fstat(f.fileno()).st_size<=limit:
                return json.load(f)
    except (OSError,ValueError):
        pass


def neighbors(b,k,end):
    n,d = b.n,b.d
    rows = [[]]
    if isinstance(d,Matrix):
        import numpy as np
        from scipy.spatial import cKDTree
        tree = cKDTree(b.xy[1:])
        ids = tree.query(b.xy[1:],k=min(n,k+1),workers=1)[1]
        return [[]]+[[int(v)+1 for v in row if v!=i] for i,row in enumerate(np.atleast_2d(ids))]
    for i in b.nodes:
        if now()>end:
            return None
        rows.append([j for j in sorted(b.nodes,key=d[i].__getitem__)[:k+1] if i!=j][:k])
    return rows


def savings(b,near,end,rng=None):
    n,d,q,C = b.n,b.d,b.q,b.C
    routes = [None]+[(i,) for i in b.nodes]
    owner = list(range(n+1))
    D,P = q[:n+1],[0]+q[n+1:]
    edges = []
    lam = rng.uniform(.55,1.65) if rng else 1
    for i in b.nodes:
        if now()>=end:
            break
        for j in near[i]:
            if D[i]+D[j]<=C and P[i]+P[j]<=C:
                gain = d[0][i]+d[0][j]-lam*d[i][j]
                edges.append((gain*(rng.uniform(.80,1.20) if rng else 1),i,j))
    edges.sort(reverse=True)
    for gain,i,j in edges:
        a,h = owner[i],owner[j]
        if a==h or D[a]+D[h]>C or P[a]+P[h]>C:
            continue
        if now()>=end:
            break
        x,y = routes[a],routes[h]
        if i not in (x[0],x[-1]) or j not in (y[0],y[-1]):
            continue
        z = (x if i==x[-1] else x[::-1]) + (y if j==y[0] else y[::-1])
        if not b.feasible(b.expand(z)):
            z = z[::-1]
            if not b.feasible(b.expand(z)):
                continue
        for v in y:
            owner[v]=a
        routes[a],routes[h] = z,None
        D[a]+=D[h]
        P[a]+=P[h]
    return [b.expand(r) for r in routes if r]


def combine(b,first,second):
    # The connected components of the overlap graph have identical
    # service sets in both plans, even when customers are split.
    left={v:i for i,r in enumerate(first) for v in r}
    right={v:i for i,r in enumerate(second) for v in r}
    visited=set()
    chosen=[]
    for j,r in enumerate(first):
        if j in visited:
            continue
        a,c=[],[]
        seen=set()
        visited.add(j)
        stack=[j]
        while stack:
            u=stack.pop()
            a.append(first[u])
            for v in first[u]:
                k=right[v]
                if k in seen:
                    continue
                seen.add(k)
                c.append(second[k])
                for w in second[k]:
                    z=left[w]
                    if z not in visited:
                        visited.add(z)
                        stack.append(z)
        chosen.extend(a if sum(map(b.cost,a))<sum(map(b.cost,c)) else c)
    return chosen


class Search:
    def __init__(self,b,path,role,end):
        self.b,self.path,self.role,self.end=b,path,role,end
        self.rng=random.Random(5807+role)
        self.plan=[(i,i+b.n) for i in b.nodes]
        self.best=2*sum(b.d[0])
        self.last=now()
        self.stamp=0

    def sync(self):
        try:
            stamp=os.stat(self.path+'share').st_mtime_ns
            if stamp!=self.stamp:
                self.stamp=stamp
                end,obj,plan=read(self.path+'share',1024+self.b.n*48)
                self.end=min(self.end,end)
                plan=list(map(tuple,plan))
                if plan!=self.plan and now()+.02<self.end:
                    old=self.plan
                    oldcost=self.best
                    if obj<self.best:
                        self.plan=plan
                        self.best=obj
                        self.last=now()
                    if self.b.n<4000:
                        self.offer(combine(self.b,old,plan))
                    return self.best<oldcost
        except (OSError,TypeError,ValueError):
            pass
        return False

    def offer(self,plan,proof=False,bound=0):
        obj=sum(map(self.b.cost,plan))
        if obj<self.best:
            if not all(self.b.feasible(r) for r in plan):
                return
            if len(set(v for r in plan for v in r))!=2*self.b.n:
                return
            self.plan=list(map(tuple,plan))
            self.best=obj
            self.last=now()
        elif not proof and not bound:
            return
        write(self.path+str(self.role),[self.plan,proof,bound])


def enumerate_routes(b,end):
    # Held-Karp states retain nondominated (peak load, distance) labels.
    n,q,C,d,loc=b.n,b.q,b.C,b.d,b.loc
    level={(1<<(i-1),i):[(q[i],d[0][loc[i]],(i,),q[i] if i>n else 0)]
           for i in range(1,2*n+1)}
    pool={}
    while level:
        nxt={}
        for (mask,last),labels in level.items():
            if now()>=end or len(nxt)>95000 or len(pool)>135000:
                return None
            row=d[loc[last]]
            for peak,cost,r,p in labels:
                val=cost+row[0]
                if mask not in pool or val<pool[mask][0]:
                    pool[mask]=(val,r)
                for v in range(1,2*n+1):
                    bit=1<<(v-1)
                    if mask&bit or last==n+v:
                        continue
                    pp=p+(q[v] if v>n else 0)
                    m=max(peak,pp) if v>n else peak+q[v]
                    if m>C:
                        continue
                    z=cost+row[loc[v]]
                    key=(mask|bit,v)
                    old=nxt.get(key,())
                    if any(a<=m and c<=z for a,c,_,_ in old):
                        continue
                    nxt[key]=[t for t in old if t[0]<m or t[1]<z]+[(m,z,r+(v,),pp)]
        level=nxt
    return [r for val,r in pool.values()]


def model(routes,costs,m):
    import highspy as hs
    import numpy as np
    h=hs.Highs()
    for param,val in [('output_flag',False),('threads',1),('random_seed',11),
                      ('mip_rel_gap',0.),('mip_abs_gap',0.)]:
        h.setOptionValue(param,val)
    h.addRows(m,np.ones(m),np.ones(m),0,[],[],[])
    starts=np.cumsum([0]+list(map(len,routes)),dtype=np.int32)
    ids=np.fromiter((v-1 for r in routes for v in r),np.int32,count=int(starts[-1]))
    k=len(routes)
    h.addCols(k,costs,np.zeros(k),np.full(k,hs.kHighsInf),len(ids),starts,ids,np.ones(len(ids)))
    return h


def integer(h,routes,warm,end):
    import highspy as hs
    import numpy as np
    k=len(routes)
    if now()+.02>=end:
        return None,0
    idx=np.arange(k,dtype=np.int32)
    h.changeColsIntegrality(k,idx,np.ones(k,dtype=np.uint8))
    h.changeColsBounds(k,idx,np.zeros(k),np.ones(k))
    hint=set(warm)
    values=np.array([float(r in hint) for r in routes])
    if hint and sum(values)==len(hint):
        h.setSolution(k,idx,values)
    h.setOptionValue("time_limit",max(.001,end-now()))
    h.run()
    sol=h.getSolution()
    if not sol.value_valid or h.getInfo().primal_solution_status!=hs.SolutionStatus.kSolutionStatusFeasible:
        return None,0
    return [r for r,x in zip(routes,sol.col_value) if x>.5],h.getInfo().mip_dual_bound


def exact(s):
    b=s.b
    routes=enumerate_routes(b,min(s.end-.25,now()+1.35))
    if not routes or now()+.2>s.end:
        return False
    warm={tuple(sorted(r)) for r in s.plan}
    h=model(routes,list(map(b.cost,routes)),2*b.n)
    plan,lb=integer(h,routes,[r for r in routes if tuple(sorted(r)) in warm],min(s.end,now()+3))
    if plan:
        val=sum(map(b.cost,plan))
        cert=lb-max(1e-5,abs(lb)*1e-9)>val-1
        s.offer(plan,cert,lb)
        return cert
    return False


def small_relax(s,end):
    """Project any plan onto each commodity. Shortcut using the metric
    closure, and solve the two capacitated partitions by subset DP.
    """
    b=s.b
    n,q,C=b.n,b.q,b.C
    N=1<<n
    d=[list(row) for row in b.d]
    for k,line in enumerate(d):
        for r in d:
            first=r[k]
            for j in range(n+1):
                r[j]=min(r[j],first+line[j])
    inf=10**32
    costs=[0]*N
    order=[()]*N
    paths=[None]*N
    paths[0]={0:(0,())}
    D=[0]*N
    P=[0]*N
    for mask in range(1,N):
        if mask%128==0 and now()>=end:
            return False
        paths[mask]={}
        bit=mask&-mask
        a=bit.bit_length()
        D[mask]=D[mask-bit]+q[a]
        P[mask]=P[mask-bit]+q[a+n]
        left=mask
        while left:
            bit=left&-left
            left-=bit
            i=bit.bit_length()
            z,r=min((u+d[j][i],t) for j,(u,t) in paths[mask-bit].items())
            paths[mask][i]=z,r+(i,)
        costs[mask],order[mask]=min((u+d[j][0],t) for j,(u,t) in paths[mask].items())
    tables=[]
    for amounts in (D,P):
        val=[0]*N
        for mask in range(1,N):
            if amounts[mask]<=C:
                val[mask]=costs[mask]
                continue
            best=inf
            bit=mask&-mask
            rest=mask^bit
            t=rest
            while True:
                if amounts[t+bit]<=C:
                    best=min(best,costs[t+bit]+val[rest-t])
                if not t:
                    break
                t=(t-1)&rest
            val[mask]=best
            if mask%16==0 and now()>=end:
                return False
        tables.append(val)
    lower=max(t[-1] for t in tables)
    # Test physical tours in both directions as simultaneous routes.
    value=[0]*N
    pieces=[None]*N
    for mask in range(1,N):
        if now()>=end:
            return False
        if max(P[mask],D[mask])<=C:
            r=order[mask]
            for v in (r,r[::-1]):
                path=b.expand(v)
                if b.feasible(path) and b.cost(path)==costs[mask]:
                    pieces[mask]=(path,)
                    value[mask]=costs[mask]
                    break
            if pieces[mask]:
                continue
        best=inf
        bit=mask&-mask
        rest=mask^bit
        if rest==0:
            return False
        t=rest
        while t:
            if value[mask-t]+value[t]<best:
                best=value[mask-t]+value[t]
                pieces[mask]=pieces[mask-t]+pieces[t]
            t=(t-1)&rest
        value[mask]=best
    cert=lower>=min(s.best,value[-1])
    s.offer(pieces[-1],cert,lower)
    if cert:
        return True
    # Screen every pair of service masks. Any improving solution must
    # consist entirely of routes that pass this test, including routes
    # that revisit the same physical site.
    ub=s.best
    if now()+.08>=end or ub>=10**15 or max(costs)>=10**15:
        return False
    import numpy as np
    ys=np.flatnonzero(np.asarray(P)<=C)
    dist=np.asarray(costs,dtype=np.int64)
    pv=np.asarray(tables[1],dtype=np.int64)[N-1-ys]
    cand=[]
    for x in range(N):
        if D[x]>C:
            continue
        if now()>=end:
            return False
        z=tables[0][N-1-x]
        if costs[x]+z>=ub:
            continue
        good=ys[dist[x|ys]+np.maximum(pv,z)<ub]
        for y0 in good:
            y=int(y0)
            if x or y:
                cand.append((x,y,ub-max(z,tables[1][N-1-y])))
        if len(cand)>4000:
            return False
    pool={}
    for r in s.plan:
        put(pool,r,b.cost(r))
    orig=b.d
    for x,y,cut in cand:
        if now()>=end:
            return False
        # Held-Karp in the metric closure bounds any suffix. In a route
        # serving both visits we may swap delivery ahead of pickup at
        # the same locations without increasing any prefix load.
        best=cut
        win=None
        seen={}
        def dfs(a,u,v,peak,p,z,r):
            nonlocal best,win
            if now()>=end:
                raise TimeoutError
            mask=u|v
            if not mask:
                z+=orig[a][0]
                if z<best:
                    best,win=z,r
                return
            if z+min(d[a][k]+cost for k,(cost,_) in paths[mask].items())>=best:
                return
            key=(a,u,v)
            labels=seen.setdefault(key,[])
            if any(h<=peak and c<=z for h,c in labels):
                return
            labels.append((peak,z))
            edges=[]
            while mask:
                bit=mask&-mask
                mask-=bit
                j=bit.bit_length()
                zz=z+orig[a][j]
                if u&bit:
                    h=peak+q[j]
                    if h<=C:
                        edges.append((zz,j,u-bit,v,h,p,j))
                elif p+q[j+n]<=C:
                    pp=p+q[j+n]
                    edges.append((zz,j,u,v-bit,max(peak,pp),pp,j+n))
            for zz,j,w,e,h,pp,k in sorted(edges):
                if zz<best:
                    dfs(j,w,e,h,pp,zz,r+(k,))
        try:
            dfs(0,x,y,0,0,0,())
        except TimeoutError:
            return False
        if win:
            put(pool,win,best)
    if now()+.04>=end:
        return False
    routes=[r for c,r in pool.values()]
    hint=[pool[tuple(sorted(r))][1] for r in s.plan]
    h=model(routes,[c for c,r in pool.values()],2*n)
    plan,bound=integer(h,routes,hint,end)
    if plan:
        val=sum(map(b.cost,plan))
        cert=bound-max(.00001,abs(bound)*1.e-9)>val-1
        s.offer(plan,cert,min(bound,ub))
        return cert
    return False


def worker(path,base,role,end):
    b=Problem(path)
    b.profile()
    s=Search(b,base,role,end)
    if role==0:
        if b.n<=13 and b.maxlen>=10 and b.n>=7:
            if small_relax(s,min(s.end-.08,now()+1.65)):
                return
        elif b.n<=12 or b.maxlen<=4 and (2*b.n)**b.maxlen<180000:
            if exact(s):
                return
    near=neighbors(b,min(75,b.n-1),s.end)
    if near is None:
        return
    s.offer(savings(b,near,s.end))
    improve(s,near)


def put(pool,r,c):
    key=tuple(sorted(r))
    old=pool.get(key)
    if old is None or c<old[0]:
        pool[key]=(c,r)


def seed_short(b,nodes,near,k,end):
    """Two-site patterns and consecutive deliveries/pickups sharing a middle stop."""
    n,d,C,q=b.n,b.d,b.C,b.q
    rad=d[0]
    pool={}
    for i in nodes:
        put(pool,(i,i+n),2*rad[i])
        put(pool,(i,),2*rad[i])
        put(pool,(i+n,),2*rad[i])
    for i in nodes:
        if now()>=end:
            break
        a=i+n
        left=[]
        right=[]
        for j in near[i][:k]:
            t=j+n
            c=rad[i]+rad[j]+d[i][j]
            put(pool,(i,t),c)
            put(pool,(j,a),c)
            dd=q[i]+q[j]<=C
            pp=q[a]+q[t]<=C
            if dd:
                left.append(j)
                put(pool,(j,i,a),c)
                put(pool,(i,j,t),c)
                put(pool,(i,j),c)
            if pp:
                right.append(j)
                put(pool,(i,a,t),c)
                put(pool,(j,t,a),c)
                put(pool,(a,t),c)
            if dd and pp:
                put(pool,(i,a,j,t) if q[a]+q[j]<=C else (j,t,i,a),c)
        for j in left[:8]:
            u=d[i][j]+rad[j]
            for l in right[:8]:
                if j==l:
                    continue
                z=l+n
                put(pool,(j,i,a,z),u+d[i][l]+rad[l])
                if q[a]+q[j]<=C:
                    put(pool,(i,a,j,z),rad[i]+d[i][j]+d[j][l]+rad[l])
                if q[i]+q[z]<=C:
                    put(pool,(j,z,i,a),rad[j]+d[j][l]+d[i][l]+rad[i])
    return pool


def make_lp(pool,items,cuts=()):
    import numpy as np
    costs,routes=zip(*pool.values())
    mapping={v:i+1 for i,v in enumerate(items)}
    h=model([tuple(mapping[v] for v in r) for r in routes],costs,len(items))
    h.setOptionValue('presolve','off')
    h.setOptionValue('solver','simplex')
    if cuts:
        starts=[0]
        idx=[]
        for t in cuts:
            idx.extend(j for j,r in enumerate(routes) if len(t.intersection(r))>=2)
            starts.append(len(idx))
        h.addRows(len(cuts),np.full(len(cuts),-1e20),np.ones(len(cuts)),len(idx),starts,idx,np.ones(len(idx)))
    return h,routes


def solve_lp(pool,items,cuts,end):
    import highspy as hs
    if now()+.025>=end:
        return None
    h,routes=make_lp(pool,items,cuts)
    if now()+.01>=end:
        return None
    h.setOptionValue('time_limit',end-now())
    h.run()
    if h.getModelStatus()!=hs.HighsModelStatus.kOptimal:
        return None
    sol=h.getSolution()
    return h.getObjectiveValue(),dict(zip(items,sol.row_dual)),list(zip(cuts,sol.row_dual[len(items):])),list(zip(routes,sol.col_value,sol.col_dual))


def triples(lp,limit):
    # Each unit-cover row is used once, so at most one route uses two
    # or more of any triple. Separate via the fractional overlap graph.
    from itertools import combinations
    import collections
    graph=collections.defaultdict(dict)
    both=collections.defaultdict(float)
    for r,x,rc in lp[3]:
        if 1e-6<x<1-1e-6:
            v=sorted(r)
            for a,b in combinations(v,2):
                graph[a][b]=graph[b][a]=graph[a].get(b,0.)+x
            for t in combinations(v,3):
                both[t]+=x
    out=[]
    for i,links in graph.items():
        for j,a in links.items():
            if i<j:
                for k,b in graph[j].items():
                    if k>j and k in links:
                        gap=a+b+links[k]-2*both.get((i,j,k),0)-1
                        if gap>1.e-5:
                            out.append((gap,(i,j,k)))
    out.sort(reverse=True)
    return [frozenset(t) for _,t in out[:limit]]


def recombine(s,pool,fixed,warm,items,lp,end):
    if now()+.03>=end:
        return False
    if lp:
        active=[r for r,x,rc in lp[3] if x>.5]
        if all(x<.000001 or x>.999999 for r,x,rc in lp[3]):
            s.offer(fixed+active)
            return True
    for r in warm:
        put(pool,r,s.b.cost(r))
    hint=[pool[tuple(sorted(r))][1] for r in warm]
    active_cuts=[t for t,x in lp[2] if x<-.00001] if lp and end-now()>.45 else []
    h,routes=make_lp(pool,items,active_cuts)
    h.setOptionValue('presolve','choose')
    h.setOptionValue('solver','choose')
    plan,lb=integer(h,routes,hint,end)
    if plan:
        s.offer(fixed+plan)
    return False


def price_short(b,items,near,lp,pool,k,end,width=7):
    """Label extension with peak and pickup resources, pruned per endpoint.
    Keep low reduced cost prefixes with different amounts of capacity left.
    """
    n,d,q,C=b.n,b.d,b.q,b.C
    dual=lp[1]
    cutmap={i:[] for i in items}
    for t,x in lp[2]:
        if x<-.00001:
            for v in t:
                a,c=t.difference((v,))
                cutmap[v].append((a,c,-x))
    usecuts=any(cutmap.values())
    loc=b.loc
    rad=d[0]
    gains={}
    source={i:rad[loc[i]]-dual[i] for i in items}
    for reverse in (False,True):
        front={}
        options={}
        for i in items:
            j=loc[i]
            pick=(i>n)!=reverse
            front[i]=[(rad[j]-dual[i],q[i],q[i] if pick else 0,(i,))]
            options[i]=[(v,d[j][loc[v]]-dual[v],q[v],(v>n)!=reverse)
                        for l in [j]+near[j][:k] for v in (l,l+n)
                        if v in dual and v!=i and not (l==j and pick)]
        for depth in range(1,min(9,b.maxlen)):
            nex={}
            for u,labels in front.items():
                if now()>=end:
                    break
                for z,peak,p,r in labels:
                    for v,delta,w,pick in options[u]:
                        if pick:
                            pp=p+w
                            if pp>C:
                                continue
                            mm=max(peak,pp)
                        else:
                            mm=peak+w
                            if mm>C:
                                continue
                            pp=p
                        if v in r:
                            continue
                        nz=z+delta
                        # A direct trip to this stop dominates the entire
                        # prefix if it costs less and uses less capacity.
                        if nz>=source[v]-.000001:
                            continue
                        if usecuts:
                            for a,c,pen in cutmap[v]:
                                if (a in r)!=(c in r):
                                    nz+=pen
                            if nz>=source[v]-.000001:
                                continue
                        nr=r+(v,)
                        val=nz+rad[loc[v]]
                        if val<-.00001:
                            key=tuple(sorted(nr))
                            if key not in gains or val<gains[key][0]:
                                gains[key]=(val,nr[::-1] if reverse else nr)
                        nex.setdefault(v,[]).append((nz,mm,pp,nr))
            if now()>=end or not nex:
                break
            front={}
            for v,labels in nex.items():
                labels.sort()
                kept=[]
                for label in labels:
                    z,m,p,r=label
                    dominated=False
                    for _,a,c,_ in kept:
                        if a<=m and c<=p:
                            dominated=True
                            break
                    if dominated:
                        continue
                    kept.append(label)
                    if len(kept)==width:
                        break
                front[v]=kept
    hit=dict.fromkeys(items,0)
    for _,r in sorted(gains.values()):
        if any(hit[v]<4 for v in r):
            for v in r:
                hit[v]+=1
            put(pool,r,b.cost(r))
    return len(gains)


def compact(pool,lp,keep):
    out={}
    for r,x,rc in lp[3]:
        if rc<keep or len(r)==1:
            out[tuple(sorted(r))]=pool[tuple(sorted(r))]
    return out


class Master:
    def __init__(self,items):
        import highspy as hs
        import numpy as np
        m=len(items)
        h=hs.Highs()
        for param,val in [('output_flag',False),('threads',1),('random_seed',11),
                          ('presolve','off'),('solver','simplex')]:
            h.setOptionValue(param,val)
        h.addRows(m,np.ones(m),np.ones(m),0,[],[],[])
        self.h=h
        self.items=items
        self.index={v:j for j,v in enumerate(items)}
        self.touched={v:set() for v in items}
        self.incidence={v:[] for v in items}
        self.cuts=[]
        self.routes=[]
        self.keys={}

    def update(self,pool,cuts,end):
        import highspy as hs
        import numpy as np
        h=self.h
        m=len(self.items)
        if now()+.01>=end:
            return
        if cuts:
            rows=[]
            starts=[0]
            for t in cuts:
                if t in self.cuts:
                    continue
                a,b,c=t
                va,vb,vc=self.touched[a],self.touched[b],self.touched[c]
                for v in t:
                    self.incidence[v].append(m+len(self.cuts))
                self.cuts.append(t)
                rows.extend(sorted((va&vb)|(vb&vc)|(va&vc)))
                starts.append(len(rows))
            k=len(starts)-1
            if k:
                h.addRows(k,np.full(k,-1e20),np.ones(k),len(rows),starts,rows,np.ones(len(rows)))
        cols=[]
        vals=[]
        starts=[0]
        for key,(cost,r) in pool.items():
            prev=self.keys.get(key)
            if prev is not None:
                j,z=prev
                if z>cost:
                    self.keys[key]=j,cost
                    self.routes[j]=r
                    h.changeColCost(j,cost)
                continue
            j=len(self.routes)
            self.keys[key]=j,cost
            self.routes.append(r)
            vals.append(cost)
            once=set()
            more=set()
            for v in r:
                self.touched[v].add(j)
                cols.append(self.index[v])
                for t in self.incidence[v]:
                    if t in once:
                        more.add(t)
                    once.add(t)
            cols.extend(more)
            starts.append(len(cols))
        k=len(vals)
        if k:
            h.addCols(k,vals,np.zeros(k),np.full(k,hs.kHighsInf),len(cols),starts,cols,np.ones(len(cols)))
        if now()+.005>=end:
            return
        h.setOptionValue('time_limit',end-now()+h.getRunTime())
        h.run()
        if h.getModelStatus()!=hs.HighsModelStatus.kOptimal:
            return
        sol=h.getSolution()
        return h.getObjectiveValue(),dict(zip(self.items,sol.row_dual)),list(zip(self.cuts,sol.row_dual[m:])),list(zip(self.routes,sol.col_value,sol.col_dual))


def dive(s,master,fixed,lp,end,noise=0.):
    import highspy as hs
    import numpy as np
    h=master.h
    touched=[]
    basis=h.getBasis()
    rng=s.rng
    routes=master.routes
    values=[x for r,x,rc in lp[3]]
    try:
        while now()+.012<end:
            choices=[(x*(1+noise*rng.random()) if noise else x,i) for i,x in enumerate(values) if 1e-6<x<.999999]
            if not choices:
                s.offer(fixed+[r for r,x in zip(routes,values) if x>.5])
                break
            choices.sort(reverse=True)
            batch=[]
            for val,i in choices:
                if batch and (values[i]<.68 or len(batch)>=max(1,len(choices)//16)):
                    break
                batch.append(i)
            h.changeColsBounds(len(batch),np.array(batch,np.int32),np.ones(len(batch)),np.ones(len(batch)))
            touched.extend(batch)
            h.setOptionValue('time_limit',max(.001,end-now()+h.getRunTime()))
            h.run()
            if h.getModelStatus()!=hs.HighsModelStatus.kOptimal:
                break
            values=h.getSolution().col_value
    finally:
        if touched:
            h.changeColsBounds(len(touched),np.array(touched,np.int32),np.zeros(len(touched)),np.full(len(touched),hs.kHighsInf))
            h.setBasis(basis)


def short_region(s,group,near,end,levels,full=False):
    b,n=s.b,s.b.n
    warm=[s.plan[j] for j in group]
    items=sorted(x for r in warm for x in r)
    wanted=set(items)
    fixed=[r for r in s.plan if r[0] not in wanted]
    nodes=sorted(set(b.loc[v] for v in items))
    valid=set(nodes)
    local={v:[j for j in near[v] if j in valid] for v in nodes}
    pool=seed_short(b,nodes,local, min(16,max(7,2200//len(nodes))) if full else 8,end)
    pool={key:val for key,val in pool.items() if wanted.issuperset(key)}
    for r in warm:
        put(pool,r,b.cost(r))
    for v in items:
        for c,r in s.bank.get(v,()):
            if wanted.issuperset(r):
                put(pool,r,c)
    master=Master(items)
    lp=master.update(pool,[],end)
    if not lp:
        return
    unit=max(.25,lp[0]/len(items)*.035)
    if full:
        dive(s,master,fixed,lp,min(end,now()+.28))
    checks=0
    solved=False
    for it in range(levels):
        if full and n==len(nodes) and len(items)==2*n:
            s.sync()
            end=min(end,s.end)
        if now()+.062>=end:
            break
        limit=min(len(nodes),len(near[1]),[7,13,21,35,52,78,110][min(6,checks)] if full else 6+it*3)
        new=triples(lp,40) if it>0 else []
        gain=price_short(b,items,local,lp,pool,limit,end-.06,width=(5 if it<3 else 8))
        if gain<len(items)//2 or it%3==2:
            checks+=1
        if not gain and not new:
            if checks>=4 or limit>=len(nodes)-1:
                solved=True
                break
            continue
        lp=master.update(pool,new,end)
        if not lp:
            return
        if all(x<1.e-6 or x>.999999 for _,x,_ in lp[3]):
            s.offer(fixed+[r for r,x,_ in lp[3] if x>.5])
        elif full and it in (2,6,12):
            dive(s,master,fixed,lp,min(end,now()+.72))
    keep={}
    for r,x,rc in lp[3]:
        if rc<unit*2.5:
            keep.setdefault(min(r),[]).append(pool[tuple(sorted(r))])
    s.bank.update(keep)
    if all(x<1.e-6 or x>.999999 for _,x,_ in lp[3]):
        s.offer(fixed+[r for r,x,_ in lp[3] if x>.5])
        return solved
    if now()+.02<end:
        dive(s,master,fixed,lp,min(end,now()+(1.25 if full else .3)))
    if full and now()+.35<end:
        for it in range(3):
            if now()+.35>=end or s.best-sum(map(b.cost,fixed))-lp[0]<.9:
                break
            dive(s,master,fixed,lp,min(end,now()+.85),.08+it*.1)
    if (full or levels>=6) and now()+.06<end:
        if len(items)==2*n:
            s.sync()
        small=compact(pool,lp,unit*1.25)
        warm=[r for r in s.plan if r[0] in wanted]
        fixed=[r for r in s.plan if r[0] not in wanted]
        recombine(s,small,fixed,warm,items,lp,min(end,now()+(3. if full else .18)))
    return False


def regional(s,near):
    b,n,rng=s.b,s.b.n,s.rng
    s.bank={}
    # Rotate sector boundaries. Groups consist of complete routes so that
    # the exterior remains feasible even when requests have been split.
    x0,y0=b.xy[0]
    phase=0
    if n<=235 and s.role==0:
        if short_region(s,list(range(len(s.plan))),near,min(s.end,now()+17),23,True):
            return
        phase=1
    while now()+.08<s.end:
        s.sync()
        before=s.best
        center=rng.random()*math.tau
        use_angle=(phase+s.role)%2==0
        target=(65 if s.role==0 else 48) if phase==0 else rng.randrange(68,112)
        parts=max(1,round(n/target))
        if parts==1 and phase:
            if short_region(s,list(range(len(s.plan))),near,min(s.end,now()+8),16,True):
                return
            if before==s.best and phase>1:
                return
            phase+=1
            continue
        left=list(s.plan)
        for chunk in range(parts):
            if now()+.1>=s.end or not left:
                break
            if use_angle:
                def angle(r):
                    x,y=b.xy[max((b.loc[v] for v in r),key=b.d[0].__getitem__)]
                    return (math.atan2(y-y0,x-x0)-center)%math.tau
                left.sort(key=angle)
            else:
                if phase>1 and chunk%3==0:
                    pivot=b.loc[rng.choice(rng.choice(left))]
                else:
                    pivot=max((b.loc[v] for r in left for v in r),key=b.d[0].__getitem__)
                row=b.d[pivot]
                left.sort(key=lambda r:sum(row[b.loc[v]] for v in r)/len(r))
            count=max(1,round(len(left)/(parts-chunk)))
            block=set(left[:count])
            left=left[count:]
            group=[j for j,r in enumerate(s.plan) if r in block]
            if not group:
                continue
            time_left=(s.end-now())/(parts-chunk)
            cap=min(s.end,now()+min(.68 if not phase else 2.6,time_left*1.45))
            levels=(3 if time_left>.25 else 1) if not phase else (7 if time_left>.58 else 4)
            short_region(s,group,near,cap,levels)
        phase+=1
        if before==s.best and now()-s.last>max(5.,n*.027):
            return


class Local:
    """A stop is either combined, delivery only, or pickup only.
    Insertion adds delivery to every earlier arc and pickup to every later arc.
    """
    def __init__(self,b,rng):
        self.b=b
        self.n=n=b.n
        self.rng=rng
        self.C=b.C
        self.d=b.d
        self.loc=[0]+list(b.nodes)*3
        self.D=[0]+b.q[1:n+1]*2+[0]*n
        self.P=[0]+b.q[n+1:]+[0]*n+b.q[n+1:]
        self.describe=lru_cache(maxsize=16500)(self.describe)

    def pack(self,r):
        n=self.n
        out=[]
        for v in r:
            if v>n and out and out[-1]==v:
                out[-1]=v-n
            else:
                out.append(v+n)
        return tuple(out)

    def unpack(self,r):
        n=self.n
        out=[]
        for v in r:
            if v<=n:
                out.extend((v,v+n))
            else:
                out.append(v-n)
        return tuple(out)

    def ok(self,r):
        D,P,C=self.D,self.P,self.C
        load=sum(map(D.__getitem__,r))
        if load>C:
            return False
        prev=0
        for v in r:
            load+=P[v]-D[v]
            if load>C or (self.n<v<=2*self.n and prev==v+self.n):
                return False
            prev=v
        return True

    def describe(self,r):
        D,P,loc,C,d=self.D,self.P,self.loc,self.C,self.d
        slack=C-sum(map(D.__getitem__,r))
        before=[slack]
        after=[slack]
        a=z=0
        coords=[0]
        for v in r:
            i=loc[v]
            z+=d[a][i]
            coords.append(i)
            a=i
            slack+=D[v]-P[v]
            before.append(min(before[-1],slack))
            after.append(slack)
        for j in range(len(r)-1,-1,-1):
            if after[j]>after[j+1]:
                after[j]=after[j+1]
        coords.append(0)
        return z+d[a][0],before,after,coords

    def bestpos(self,r,v,limit):
        _,before,after,coords=self.describe(r)
        a,b=self.D[v],self.P[v]
        if before[0]<a or after[-1]<b:
            return None
        n=self.n
        row=self.d[self.loc[v]]
        best=None
        for k in range(len(before)):
            if before[k]<a:
                break
            if after[k]<b:
                continue
            i,j=coords[k],coords[k+1]
            inc=row[i]+row[j]-self.d[i][j]
            if inc<limit:
                if v>n:
                    if v<=2*n and k and r[k-1]==v+n:
                        continue
                    if v>2*n and k<len(r) and r[k]==v-n:
                        continue
                limit=inc
                best=inc,k
        return best

    def polish(self,r):
        if len(r)<3 or len(r)>120:
            return r
        d,loc=self.d,self.loc
        for trial in range(5):
            coords=[0]+list(map(loc.__getitem__,r))+[0]
            change=0
            best=None
            for k in range(len(r)-1):
                a,b=coords[k],coords[k+1]
                for j in range(k+2,len(r)+1):
                    c,e=coords[j],coords[j+1]
                    diff=d[a][c]+d[b][e]-d[a][b]-d[c][e]
                    if diff<change:
                        t=r[:k]+r[k:j][::-1]+r[j:]
                        if self.ok(t):
                            best=t
                            change=diff
            if best is None:
                break
            r=best
        return r

    def insert(self,group,v,noisy):
        rng=self.rng
        price=self.d[0][self.loc[v]]*2
        best=price,None,0
        limit=price+.01
        for j,r in enumerate(group):
            result=self.bestpos(r,v,limit)
            if result:
                inc,pos=result
                score=inc*(rng.uniform(.75,1.45) if noisy else 1)
                if score<limit:
                    limit=score
                    best=inc,j,pos
        return best

    def add(self,group,v,move):
        _,j,k=move
        if j is None:
            group.append((v,))
        else:
            r=group[j]
            group[j]=r[:k]+(v,)+r[k:]

    def ruin(self,old,anchor,budget,split=False,dual=None):
        rng,d,loc=self.rng,self.d,self.loc
        n=self.n
        row=d[anchor]
        group=[]
        gone=[]
        mode=rng.random()
        for r in old:
            if budget<=0 or (gone and rng.random()<.12):
                group.append(r)
                continue
            j=min(range(len(r)),key=lambda i:row[loc[r[i]]])
            if mode<.19 and not gone:
                size=len(r)
            else:
                size=min(len(r),budget,rng.randint(1,max(2,len(r)*2//3+1)))
            if mode>.8 and len(r)>=3:
                # Scattered removals prefer large shortcuts.
                pts=self.describe(r)[3]
                weight=[]
                for i in range(len(r)):
                    a,b,c=pts[i:i+3]
                    gain=d[a][b]+d[b][c]-d[a][c]
                    if dual:
                        v=r[i]
                        gain-=.6*(dual.get(v,0)+dual.get(v+n,0) if v<=n else dual.get(v-n,0))
                    weight.append((gain*rng.uniform(.45,1.55),i))
                kill={i for _,i in sorted(weight,reverse=True)[:size]}
                keep=tuple(v for i,v in enumerate(r) if i not in kill)
                gone.extend(v for i,v in enumerate(r) if i in kill)
            else:
                first=max(0,min(j-rng.randrange(size),len(r)-size))
                keep=r[:first]+r[first+size:]
                gone.extend(r[first:first+size])
            if keep:
                group.append(keep)
            budget-=size
        # Normalize adjacent split visits. Removing a block may put the
        # pickup before its mate, which can always be swapped at zero cost.
        for j,r in enumerate(group):
            if any(v>n for v in r):
                out=[]
                for v in r:
                    if v>n and out and out[-1]>n and abs(v-out[-1])==n:
                        out[-1]=min(v,out[-1])-n
                    else:
                        out.append(v)
                group[j]=tuple(out)
        mates=set(gone)
        gone=[v-n if n<v<=2*n and v+n in mates else v for v in gone if v<=2*n or v-n not in mates]
        rng.shuffle(gone)
        order=rng.randrange(7)
        if order==0:
            gone.sort(key=lambda v:max(self.D[v],self.P[v]),reverse=True)
        elif order==1:
            gone.sort(key=lambda v:d[0][loc[v]],reverse=True)
        elif order==2:
            gone.sort(key=lambda v:row[loc[v]])
        noisy=rng.random()<.22
        for v in gone:
            move=self.insert(group,v,noisy)
            if v<=n and split and move[0]>0 and (move[1] is None or rng.random()<.32):
                test=group.copy()
                m1=self.insert(test,v+n,False)
                self.add(test,v+n,m1)
                m2=self.insert(test,v+2*n,False)
                if m1[0]+m2[0]<move[0]:
                    group=test
                    self.add(group,v+2*n,m2)
                    continue
            self.add(group,v,move)
        orig=set(old)
        return [self.polish(r) if r not in orig else r for r in group]

    def exchange(self,group,end):
        # Best feasible string exchange in one pair of nearby routes.
        if len(group)<2:
            return group
        a,c=group[:2]
        if len(a)*len(c)>2500:
            return group
        d,D,P=self.d,self.D,self.P
        ca,ba,ea,pa=self.describe(a)
        cc,bc,ec,pc=self.describe(c)
        best=0
        x=y=None
        for i in range(len(a)+1):
            if now()>end:
                break
            for j in range(len(c)+1):
                # Swap tails and short strings, using only boundary edges.
                for l,m in [(len(a),len(c)),(i+1,j),(i,j+1),(i+1,j+1),(i+2,j+1),(i+1,j+2),(i+2,j+2)]:
                    if l>len(a) or m>len(c):
                        continue
                    diff=0
                    if l>i:
                        diff+=d[pc[j]][pa[i+1]]+d[pa[l]][pc[m+1]]-d[pa[i]][pa[i+1]]-d[pa[l]][pa[l+1]]
                    else:
                        diff+=d[pc[j]][pc[m+1]]-d[pa[i]][pa[i+1]]
                    if m>j:
                        diff+=d[pa[i]][pc[j+1]]+d[pc[m]][pa[l+1]]-d[pc[j]][pc[j+1]]-d[pc[m]][pc[m+1]]
                    else:
                        diff+=d[pa[i]][pa[l+1]]-d[pc[j]][pc[j+1]]
                    if diff<best:
                        u=a[:i]+c[j:m]+a[l:]
                        if self.ok(u):
                            v=c[:j]+a[i:l]+c[m:]
                            if self.ok(v):
                                best,x,y=diff,u,v
        if x is not None:
            return [self.polish(r) for r in (x,y) if r]+group[2:]
        return group


def archive_mip(s,archive,end):
    b=s.b
    if now()+.07>=end:
        return {}
    fixed=[]
    warm=s.plan
    if b.n>410:
        row=b.d[s.rng.choice(b.nodes)]
        warm=sorted(s.plan,key=lambda r:min(row[b.loc[v]] for v in r))
        count=max(10,int(240/b.length))
        warm,fixed=warm[:count],warm[count:]
    items=sorted(v for r in warm for v in r)
    valid=set(items)
    for r in s.plan:
        put(archive,r,b.cost(r))
    pool={k:v for k,v in archive.items() if valid.issuperset(k)}
    lp=solve_lp(pool,items,[],end)
    if not lp:
        return {}
    unit=lp[0]/len(items)
    if len(pool)>3500:
        pool=compact(pool,lp,max(1,unit*.85))
    recombine(s,pool,fixed,warm,items,lp,end)
    return lp[1]


def long_search(s,near):
    b,n,rng=s.b,s.b.n,s.rng
    L=Local(b,rng)
    pack=L.pack
    unpack=L.unpack
    m=s.role==0
    archive={}
    for r in s.plan:
        put(archive,r,b.cost(r))
    plan=[pack(r) for r in s.plan]
    cost=s.best
    scale=max(.1,sum(b.d[0])/n)
    nxt=now()+.65
    dual={}
    epoch=now()
    until=min(s.end,epoch+max(1.2,min(7.,n*.016)))
    it=0
    def obj(r):
        return L.describe(r)[0]
    while now()<s.end-.02:
        it+=1
        if (it%20==0 or it==1) and s.sync():
            plan=[pack(r) for r in s.plan]
            cost=s.best
        if m and now()>=nxt and now()+.14<s.end:
            dual=archive_mip(s,archive,min(s.end,now()+.40))
            if cost>s.best:
                plan=[pack(r) for r in s.plan]
                cost=s.best
            if len(archive)>24000:
                archive=dict(list(archive.items())[-12000:])
            nxt=now()+min(1.6,.6+.001*n)
        if now()>until:
            if n<=16 and now()-s.last>max(2.5,n*.29):
                return
            plan=[pack(r) for r in s.plan]
            cost=s.best
            epoch=now()
            until=min(s.end,epoch+max(1.2,min(7.,n*.016)))
        frac=min(1.,(now()-epoch)/max(.001,until-epoch))
        temp=scale*(.07 if m else .105)*(.025**frac)
        center=rng.choice(b.nodes)
        row=b.d[center]
        if len(plan)>3:
            indices=sorted(range(len(plan)),key=lambda j:min(row[L.loc[x]] for x in plan[j]))[:rng.randint(4,b.window)]
        else:
            indices=list(range(len(plan)))
        old=[plan[i] for i in indices]
        before=sum(map(obj,old))
        if rng.random()<.14 and len(old)>1:
            j=rng.randrange(1,len(old))
            old[1],old[j]=old[j],old[1]
            new=L.exchange(old,s.end)
        else:
            count=int(min(32,2.5*b.length+6,sum(map(len,old))*.65))
            size=rng.randint(2,max(2,count))
            new=L.ruin(old,center,size,split=(rng.random()<(.50 if m else .24)),dual=dual)
        delta=sum(map(obj,new))-before
        accept=delta<=0 or rng.random()<math.exp(-delta/temp)
        if m and (accept or delta<scale*.22):
            for r in new:
                if r not in old:
                    put(archive,unpack(r),obj(r))
        if accept:
            drop=set(indices)
            plan=[r for j,r in enumerate(plan) if j not in drop]+new
            cost+=delta
            if cost<s.best:
                s.offer([unpack(r) for r in plan])


def improve(s,near):
    b=s.b
    if b.long:
        long_search(s,near)
        return
    regional(s,near)


def radial_bound(b,end):
    # Radius in the metric closure handles rounded triangle inequalities.
    # If k routes must reach radius r, charge those k for each layer up to r.
    n,C,d=b.n,max(1,b.C),b.d
    if isinstance(d,Matrix):
        return 0
    rad=d[0].copy()
    unseen=set(b.nodes)
    while unseen:
        if now()>=end:
            return 0
        i=min(unseen,key=rad.__getitem__)
        unseen.remove(i)
        for j in unseen:
            dist=rad[i]+d[i][j]
            if dist<rad[j]:
                rad[j]=dist
    order=sorted(b.nodes,key=rad.__getitem__,reverse=True)+[0]
    mass=[0,0]
    count=[[0]*6 for _ in range(2)]
    k=1
    val=0
    for i,j in zip(order,order[1:]):
        for a in range(2):
            w=b.q[i+a*n]
            mass[a]+=w
            k=max(k,(mass[a]+C-1)//C)
            for t in range(1,6):
                if (t+1)*w>C:
                    count[a][t]+=1
                    k=max(k,(count[a][t]+t-1)//t)
        val+=2*k*(rad[i]-rad[j])
    return val


def shutdown(workers,until):
    for p in workers:
        if p.is_alive():
            p.terminate()
    for p in workers:
        p.join(min(.07,max(0,until-now())))
    for p in workers:
        if p.is_alive():
            p.kill()
    for p in workers:
        p.join(min(.12,max(0,until-now())))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--problem',required=True)
    ap.add_argument('--instance',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--time-limit',type=float,required=True)
    args=ap.parse_args()
    limit=args.time_limit
    deadline=t0+limit-max(3.5,.08*limit)
    workers=[]
    armed=threading.Event()
    def guard():
        armed.wait()
        time.sleep(max(0,deadline+.12-now()))
        try:
            shutdown(workers,deadline+.44)
        finally:
            time.sleep(max(0,deadline+.50-now()))
            os._exit(0)
    threading.Thread(target=guard,daemon=True).start()
    b=Problem(args.instance)
    n=b.n
    best=[[i,i+n] for i in b.nodes]
    a=now()
    sol=replay(b,best,True)
    rt=now()-a
    a=now()
    write(args.output,sol)
    wt=now()-a
    armed.set()
    first=last=now()
    obj=sol['objective_value']
    del sol
    # The independent checker builds (2n+1)^2 arc entries. Budget
    # extra for this on short combined solver/checker runs.
    external=max(3.5,.08*limit)
    check_extra=max(0.,min(6.4e-6*n*n,6.8,.48*limit)-external)
    floor=.04+.00004*n
    if isinstance(b.d,Matrix):
        floor+=min(.16*limit,2.6e-7*n*n)
    def stop():
        return deadline-.48-check_extra-max(2*(rt+wt),floor)
    if not obj or n==1 or now()+.2>=stop():
        return
    b.profile()
    lb=radial_bound(b,min(stop(),now()+.3))
    if lb>=obj:
        return
    import multiprocessing as mp
    ctx=mp.get_context("spawn")
    roles=[0,1] if (b.long or b.n>160) and b.n>12 and b.n<5000 else [0]
    with tempfile.TemporaryDirectory() as td:
        base=td+'/c'
        stamps={}
        try:
            for role in roles:
                if now()+.15>=stop():
                    break
                p=ctx.Process(target=worker,args=(args.instance,base,role,stop()))
                p.start()
                workers.append(p)
            done=False
            while workers and not done and now()<stop():
                alive=any(p.is_alive() for p in workers)
                for role in roles:
                    if now()>=stop():
                        break
                    path=base+str(role)
                    try:
                        t=os.stat(path).st_mtime_ns
                        if stamps.get(role)==t:
                            continue
                        stamps[role]=t
                        data=read(path,1024+48*n)
                        if not data:
                            continue
                        plan,proof,bound=data
                        a=now()
                        result=replay(b,plan)
                        rt=max(rt,now()-a)
                        val=result['objective_value']
                        if val<obj:
                            a=now()
                            write(args.output,result)
                            wt=max(wt,now()-a)
                            best,obj,last=plan,val,now()
                        if 0<bound<=obj+1e-6:
                            lb=max(bound,lb)
                        done=not obj or proof and val==obj or lb>obj-1+max(1e-5,obj*1.e-9)
                        if done:
                            break
                        write(base+'share',[stop(),obj,best])
                    except (ValueError,IndexError,TypeError,OSError):
                        continue
                if not alive or done or (lb and obj-lb<=.0005*obj and now()-last>1.3):
                    break
                time.sleep(.012)
        finally:
            stopping=now()
            shutdown(workers,deadline-.04)
            elapsed=now()-stopping
            if os.environ.get("TMPDIR") and now()+.07<deadline:
                info=dict(branch="repair" if b.long else "decomposition",
                          first_s=first-t0,search_s=stopping-first,
                          last_gain_s=last-t0,replay_s=rt,write_s=wt,shutdown_s=elapsed)
                if lb and obj:
                    info["gap_pct"]=max(0.,100*(obj-lb)/obj)
                try:
                    write(os.path.join(os.environ["TMPDIR"],"practice_profile.json"),info)
                except OSError:
                    pass


if __name__=='__main__':
    main()
