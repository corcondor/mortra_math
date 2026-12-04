"""Exact shortcut for V11 features: skip rank tests with disjoint row/column spaces."""
from potential import *

def rank_only(M,n):
    piv={};mask=(1<<n)-1
    for i in range(n):
        v=(M>>(n*i))&mask
        while v:
            j=v.bit_length()-1
            if j in piv:v^=piv[j]
            else:piv[j]=v;break
    return len(piv)

@functools.lru_cache(maxsize=8192)
def fast_potential(c,n):
    out=[];pairs=0
    for k in range(3):
        g=groups(c,k,n);fs={u:factor(m,n) for u,m in g.items()};rs={u:len(f) for u,f in fs.items()}
        D={u:tuple(coordinates(a) for a in zip(*f)) for u,f in fs.items()}
        W=0;positive=0;mx=0;gain=0;gainmax=0;neutral=0;seen=set();keys=sorted(g);rank_cache={}
        def rsum(a,b):
            m=g[a]^g[b]
            if m not in rank_cache:rank_cache[m]=rank_only(m,n)
            return rank_cache[m]
        for u,v in itertools.combinations(keys,2):
            pairs+=1
            L,R=D[u];P,Q=D[v]
            common=len(L.keys()&P.keys())>1 and len(R.keys()&Q.keys())>1
            w=witness_count(L,R,P,Q) if common else 0
            W+=w;positive+=w>0;mx=max(mx,w)
            z=u^v;key=tuple(sorted([u,v,z]))
            if key not in seen:
                seen.add(key)
                if z not in g:
                    # rank(A+B)>=max(rank A, rank B) if either intersection vanishes.
                    d=max(0,max(rs[u],rs[v])-rsum(u,v)) if common else 0
                else:
                    rr=sorted([rsum(u,v),rsum(u,z),rsum(v,z)])
                    d=rs[u]+rs[v]+rs[z]-rr[0]-rr[1]
                gain+=max(0,d);gainmax=max(gainmax,d);neutral+=d==0
        out.append([len(c)-sum(rs.values()),math.log1p(W),math.log1p(positive),math.log1p(mx),gainmax,math.log1p(gain),math.log1p(neutral)])
    return [v for col in zip(*out) for v in (min(col),sum(col)/3,max(col))],pairs

if __name__=='__main__':
    from experiment import read,unpack,dump,P,opts
    import time
    rows=read(P/'run/eval.jsonl');states=[]
    for row in rows:
        c,n=unpack(row);states.append((c,n));cs,_=opts(c,n,202612041131+row['id']*10007,0,{c});states.extend((a.state,n) for a in cs if a.legal and a.action!=STOP)
    states=list(dict.fromkeys(states));t=time.perf_counter();original=[potential(c,n) for c,n in states];old=time.perf_counter()-t
    t=time.perf_counter();fast=[fast_potential(c,n) for c,n in states];new=time.perf_counter()-t
    assert original==fast
    r=dict(states=len(states),pairs=sum(x[1] for x in original),old_seconds=old,new_seconds=new,speedup=old/new,mismatches=0,scope='Feature equivalence and isolated CPU timing, eval initial and first-step legal states; no change in search priorities or model.')
    dump(P/'run/fast_equivalence.json',r);print(r,flush=True)
