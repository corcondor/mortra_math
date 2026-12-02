"""Exact tower-field interpolation certificates over GF(2)."""
from functools import lru_cache
from structure import *
from centroid import nullspace
from gap_curriculum import is_irreducible
from eval_crt import auxiliary_cert

def mul(a,b,p):return rem(pmul(a,b),p)
def power(a,e,p):
    v=1
    while e:
        if e&1:v=mul(v,a,p)
        a=mul(a,a,p);e>>=1
    return v

def powers(a,m,p):
    out=[1]
    for _ in range(1,m):out.append(mul(out[-1],a,p))
    return tuple(out)

def fixed_basis(p,d):
    n=p.bit_length()-1
    cols=[power(1<<i,1<<d,p)^(1<<i) for i in range(n)]
    return tuple(nullspace((sum(((c>>j)&1)<<i for i,c in enumerate(cols)) for j in range(n)),n))

@lru_cache(None)
def tower_candidates(p):
    n=p.bit_length()-1
    assert is_irreducible(p)
    result=[]
    for d in range(2,n):
        if n%d:continue
        m=n//d
        if 2*m-1>(1<<d)+1:continue
        K=fixed_basis(p,d);assert len(K)==d
        for u in range(1,1<<d):
            g=mv(K,u);G=powers(g,d,p)
            if rank(G)==d:break
        else:raise AssertionError('subfield generator missing')
        z=2;Z=powers(z,m,p)
        B=tuple(mul(gp,zp,p) for zp in Z for gp in G);Bi=inverse(B)
        assert Bi is not None
        q=(1<<d)|mv(Bi,power(g,d,p));assert q.bit_length()-1==d and is_irreducible(q)
        base=min([quotient_cert(q,2),auxiliary_cert(q)]+[x['certificate'] for x in tower_candidates(q)],key=len)
        for infinity in (False,True):
            k=2*m-1-int(infinity)
            if k>1<<d:continue
            ts=tuple(mv(G,i) for i in range(k));cert=[]
            for t in ts:
                weight=1;den=1
                for s in ts:
                    if s==t:continue
                    weight=mul(weight,z^s,p);den=mul(den,t^s,p)
                weight=mul(weight,power(den,(1<<n)-2,p),p)
                tp=powers(t,m,p);cols=[]
                for b in Bi:
                    ev=xorall(mul(mv(G,(b>>(j*d))&((1<<d)-1)),tp[j],p) for j in range(m))
                    v=mv(Bi,ev);assert v<1<<d;cols.append(v)
                cert.extend((trans(cols,a),trans(cols,b),mul(weight,mv(G,c),p)) for a,b,c in base)
            if infinity:
                w=1
                for t in ts:w=mul(w,z^t,p)
                cols=tuple(b>>((m-1)*d) for b in Bi)
                cert.extend((trans(cols,a),trans(cols,b),mul(w,mv(G,c),p)) for a,b,c in base)
            cert=clean(cert)
            T=tuple(tuple(mul(1<<i,1<<j,p) for j in range(n)) for i in range(n))
            assert verify(T,cert)
            result.append(dict(d=d,m=m,q=q,infinity=infinity,base_cost=len(base),cost=len(cert),certificate=cert))
    return tuple(result)

def improve(T,seed,initial):
    rec=recognize(T,random.Random(seed),tries=96)
    if rec is None or not is_irreducible(rec[0]):return initial,None
    best=initial;info=None
    for row in tower_candidates(rec[0]):
        c=transport(rec,row['certificate']);assert verify(T,c)
        if len(c)<len(best):best=c;info={k:v for k,v in row.items() if k!='certificate'}
    return best,info
