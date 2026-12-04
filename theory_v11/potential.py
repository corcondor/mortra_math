"""Exact algebraic features for future rank drops, GF(2)."""
from env import *
import math, functools

def witness_count(L1,R1,L2,R2):
    U=basis(sorted(L1.keys() & L2.keys())); V=basis(sorted(R1.keys() & R2.keys()))
    p,q=len(U),len(V)
    if not p or not q:return 0
    def form(L,R):return [sum(((L[u]&R[v]).bit_count()%2)<<j for j,v in enumerate(V)) for u in U]
    P,Q=form(L1,R1),form(L2,R2); t=p+q
    num=(1<<t)-(1<<(t-len(basis(P))))-(1<<(t-len(basis(Q))))+(1<<(t-len(basis([x^y for x,y in zip(P,Q)]))))
    assert num>=0 and num%4==0
    return num//4

def two_space_gain(g,u,v,n,rs):
    w=u^v; A,B,C=g[u],g[v],g.get(w,0)
    rr=sorted([rank(A^C,n),rank(B^C,n),rank(A^B,n)])
    return rs[u]+rs[v]+rs.get(w,0)-rr[0]-rr[1]

@functools.lru_cache(maxsize=8192)
def potential(c,n):
    out=[];pairs=0
    for k in range(3):
        g=groups(c,k,n);fs={u:factor(m,n) for u,m in g.items()};rs={u:len(f) for u,f in fs.items()}
        D={u:tuple(coordinates(a) for a in zip(*f)) for u,f in fs.items()}
        W=0;positive=0;mx=0;gain=0;gainmax=0;neutral=0;seen=set();keys=sorted(g)
        for u,v in itertools.combinations(keys,2):
            pairs+=1
            w=witness_count(*D[u],*D[v]);W+=w;positive+=w>0;mx=max(mx,w)
            key=tuple(sorted([u,v,u^v]))
            if key not in seen:
                seen.add(key);d=two_space_gain(g,u,v,n,rs);gain+=max(0,d);gainmax=max(gainmax,d);neutral+=d==0
        out.append([len(c)-sum(rs.values()),math.log1p(W),math.log1p(positive),math.log1p(mx),gainmax,math.log1p(gain),math.log1p(neutral)])
    return [v for col in zip(*out) for v in (min(col),sum(col)/3,max(col))],pairs

def exact_checks(seed=202612041101,count=1200):
    r=random.Random(seed);checked=0
    for i in range(count):
        n=2+i%5;fs=[]
        for _ in range(2):
            A=basis([r.randrange(1,1<<n) for _ in range(r.randrange(1,n+1))]);B=basis([r.randrange(1,1<<n) for _ in range(r.randrange(1,n+1))]);k=min(len(A),len(B));A=A[:k];B=B[:k]
            M=xor(outer(a,b,n) for a,b in zip(A,B));f=factor(M,n);L,R=map(coordinates,zip(*f));fs.append((M,L,R,k))
        M,L,R,k=fs[0];N,P,Q,h=fs[1];actual=0
        for a in L.keys()&P.keys():
            for b in R.keys()&Q.keys():
                X=outer(a,b,n);actual+=rank(M^X,n)==k-1 and rank(N^X,n)==h-1;checked+=1
        assert actual==witness_count(L,R,P,Q)
        g={1:M,2:N};C=M^N if i%2 else outer(r.randrange(1,1<<n),r.randrange(1,1<<n),n)
        if C:g[3]=C
        rs={u:rank(m,n) for u,m in g.items()};d=two_space_gain(g,1,2,n,rs)
        assert d==sum(rs.values())-sum(rank(m,n) for m in subspace(g,[1,2],n).values())
    return dict(witness_count_tests=count,explicit_rank_predicates=checked,two_space_tests=count,mismatches=0)
