"""GF(2) symmetric-square dictionary bridge, inspired by GVQCC #620."""
import argparse,itertools,json,time,collections,pathlib,heapq,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'theory_v11'))
from env import bits,xor,tensor,compile_frames,verify_circuit
# Source: https://github.com/corcondor/gvqcc/blob/436e90528fa12c7bc86eccbe5b0201429904b1d1/research/q36c_27stage_quotient/quotient_audit.py
MASKS=(112,135,197,330,332,419,484,668,678,731,831,866,1040,1488,1587,1592,1634,1704,1803,1868,1890,1906,2054,2224,2380,2480,2582,2608,2640,2709,2765,2838,2916,2919,2940,2981,3029,3040,3188,3326,3420,4050)
N=12; POLY=0x1053
def mul(a,b):
    z=0
    while b:
        if b&1:z^=a
        b>>=1;a<<=1
        if a>>N:a^=POLY
    return z
IJ=tuple((i,j) for i in range(N) for j in range(i,N))
F=tuple(sum(((a>>i)&1)*((a>>j)&1)<<k for k,(i,j) in enumerate(IJ)) for a in range(1<<N))
T=tuple(sum(((mul(1<<i,1<<j)>>o)&1)<<k for k,(i,j) in enumerate(IJ)) for o in range(N))
TARGET=tuple(mul(1<<i,1<<j) for i in range(N) for j in range(N))
def reduce(x,p):
    rem=c=0
    while x:
        j=x.bit_length()-1
        if j in p:v,s=p[j];x^=v;c^=s
        else:rem^=1<<j;x^=1<<j
    return rem,c
def pivots(vs):
    p={}
    for i,v in enumerate(vs):
        r,c=reduce(v,p)
        if not r:return None
        p[r.bit_length()-1]=(r,c^(1<<i))
    return p
def refit(ms):
    p=pivots(F[a] for a in ms)
    if p is None:return None
    rc=[reduce(v,p) for v in T]
    if any(r for r,c in rc):return None
    g=[sum(((c>>i)&1)<<j for j,(r,c) in enumerate(rc)) for i in range(len(ms))]
    d=tuple((a,a,b) for a,b in zip(ms,g) if b)
    assert tensor(d,N)==TARGET
    return d
def compatible(rows,ys):
    p={}
    for a,b in zip(rows,ys):
        while a:
            j=a.bit_length()-1
            if j not in p:p[j]=(a,b);break
            x,y=p[j];a^=x;b^=y
        else:
            if b:return False
    return True
def neighbors(ms,stats):
    p=pivots(F[a] for a in ms);assert p is not None
    base=refit(ms);assert len(base)==len(ms);g=[t[2] for t in base]
    q=collections.defaultdict(list)
    for a in range(1,1<<N):
        r,c=reduce(F[a],p);q[r].append((a,c));stats['quotient_reductions']+=1
    out=set();multi=[v for r,v in q.items() if r and len(v)>1];stats['multi_cosets']+=len(multi)
    for a,c in q[0]:
        if a in ms:continue
        by=collections.defaultdict(list)
        for i in bits(c):by[g[i]].append(i)
        for rm in by.values():
            cand=tuple(sorted([b for i,b in enumerate(ms) if i not in rm]+[a]));stats['exchange_tests']+=1
            d=refit(cand)
            if d is not None and len(d)<=len(ms):out.add(tuple(t[0] for t in d))
    for v in multi:
        for k in range(2,len(v)+1):
            for S in itertools.combinations(v,k):
                add=[a for a,c in S];D=[c^S[0][1] for a,c in S[1:]]
                rows=[sum(((z>>i)&1)<<j for j,z in enumerate(D)) for i in range(len(ms))]
                support=[i for i,r in enumerate(rows) if r]
                for nr in (k+1,k):
                    for rm in itertools.combinations(support,nr):
                        stats['exchange_tests']+=1
                        if not compatible([rows[i] for i in rm],[g[i] for i in rm]):continue
                        cand=tuple(sorted([b for i,b in enumerate(ms) if i not in rm]+add))
                        d=refit(cand)
                        if d is not None and len(d)<=len(ms):out.add(tuple(t[0] for t in d))
    stats['verified_edges']+=len(out)
    return sorted(out,key=lambda x:(len(x),x))
def cx_score(ms):
    d=refit(ms);g,_=compile_frames(d,N);r=verify_circuit(g,N,TARGET)
    return r['ccx'],r['cx']
def main():
    p=argparse.ArgumentParser();p.add_argument('--nodes',type=int,default=32);p.add_argument('--out',default='quotient_results.json');p.add_argument('--priority',choices=['bfs','cx'],default='bfs');a=p.parse_args()
    start=time.perf_counter();assert len(MASKS)==42;initial=refit(MASKS);assert initial and len(initial)==42
    stats=collections.Counter();front=[(0,0,MASKS)];seen={MASKS};depth={MASKS:0};parent={};best=MASKS;bestcost=cx_score(best);initial_cost=bestcost;rows=[];expanded=0
    while front and expanded<a.nodes:
        _,_,ms=heapq.heappop(front);ns=neighbors(ms,stats);expanded+=1
        rows.append({'depth':depth[ms],'masks':ms,'neighbors':len(ns),'best_neighbor_rank':min(map(len,ns),default=len(ms))})
        for d in ns:
            if d in seen:continue
            seen.add(d);depth[d]=depth[ms]+1;parent[d]=ms
            cost=cx_score(d);heapq.heappush(front,(depth[d] if a.priority=='bfs' else cost[1],len(seen),d));stats['verified_circuits']+=1
            if cost<bestcost:best,bestcost=d,cost
        if expanded%8==0 or expanded==1:print('expanded',expanded,'seen',len(seen),'best',bestcost,flush=True)
        if len(best)<42:break
    path=[];x=best
    while x!=MASKS:path.append(x);x=parent[x]
    cert=refit(best);g,actions=compile_frames(cert,N);assert verify_circuit(g,N,TARGET)=={'ccx':bestcost[0],'cx':bestcost[1],'width':36}
    res=dict(scope='GVQCC #620 actual standalone GF(4096) tensor; same-coset symmetric dictionary exchanges only; not full DQI or paid',priority=a.priority,initial_cost=initial_cost,best_cost=bestcost,expanded=expanded,unique_states=len(seen),frontier=len(front),best_depth=depth[best],max_seen_depth=max(depth.values()),stats=dict(stats),seconds=time.perf_counter()-start,trace=list(reversed(path)),best_certificate=cert,best_gates=g,best_actions=actions,rows=rows,initial_certificate=initial)
    pathlib.Path(a.out).write_text(json.dumps(res,indent=2)+'\n');print({k:v for k,v in res.items() if k not in ['trace','best_certificate','best_gates','best_actions','rows','initial_certificate']},flush=True)
if __name__=='__main__':main()
