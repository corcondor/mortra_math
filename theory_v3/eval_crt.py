"""Auxiliary CRT interpolation: recover full polynomial product using coprime
low-degree evaluation moduli, then project into target quotient. Exact GF(2)."""
from structure import *
from functools import lru_cache

def pinv(a,p):
    r,s=p,rem(a,p);u,v=0,1
    while s:
        q,t=pdiv(r,s);r,s=s,t;u,v=v,u^pmul(q,v)
    if r!=1:raise ValueError('noncoprime')
    return rem(u,p)

def degree(p):return p.bit_length()-1

@lru_cache(None)
def pool(dmax=6):
    out=[2,3]
    for d in range(2,dmax+1):
        for q in range((1<<d)|1,1<<(d+1),2):
            if factor_blocks(q)==[q]:
                der=sum(1<<(i-1) for i in range(1,d+1,2) if q>>i&1)
                a,b=q,der
                while b:a,b=b,rem(a,b)
                if a==1:out.append(q)
    return tuple(out)

@lru_cache(maxsize=128)
def blocks(n,policy=0):
    # Multiple deterministic evaluation-node portfolios with alternative
    # repeated-root jets. Distinct irreducibles guarantee coprimality.
    target=2*n-1; q=pool();options=[]
    for p in q:
        for power in range(1,1+(3 if degree(p)==1 else 2 if degree(p)<=2 else 1)):
            z=1
            for _ in range(power):z=pmul(z,p)
            d=degree(z);c=len(quotient_cert(z,2));options.append((p,z,d,c))
    # Exact knapsack over allowed evaluation blocks, minimize local bilinear cost.
    # Policy changes objective to explore ties and downstream projection effects.
    groups={p:[] for p in q}
    for p,z,d,c in options:groups[p].append((z,d,c))
    limit=target+5;dp={0:(0,())}
    for p,choices in groups.items():
        nd=dict(dp)
        for k,(cost,arr) in dp.items():
            for z,d,c in choices:
                j=k+d
                if j>limit:continue
                penalty=(policy%3-1)*((z.bit_count()+policy//3)%3)*.03
                val=cost+c+penalty
                if j not in nd or val<nd[j][0]:nd[j]=(val,arr+(z,))
        dp=nd
    return min((v for j,v in dp.items() if j>=target),key=lambda x:(x[0],len(x[1]),x[1]))[1]

@lru_cache(maxsize=4096)
def auxiliary_cert(p,policy=0):
    return auxiliary_from_blocks(p,blocks(degree(p),policy))

@lru_cache(maxsize=8192)
def auxiliary_from_blocks(p,bs):
    n=degree(p);P=1
    if not bs or len(bs)>2*n+4:raise ValueError("bad evaluation nodes")
    for q in bs:
        if not 1<=degree(q)<=6:raise ValueError("node degree")
        pinv(P,q)
        P=pmul(P,q)
    if not 2*n-1<=degree(P)<=2*n+4:raise ValueError("node coverage")
    P=1
    for q in bs:P=pmul(P,q)
    assert degree(P)>=2*n-1
    terms=[]
    for q in bs:
        d=degree(q);h,r=pdiv(P,q);assert not r
        E=pmul(h,pinv(h,q));coords=tuple(rem(1<<j,q) for j in range(n))
        a=[trans(coords,1<<i) for i in range(d)]
        w=[rem(rem(pmul(E,1<<i),P),p) for i in range(2*d-1)]
        terms+=kara(a,a,w,2)
    return tuple(clean(terms))

if __name__=='__main__':
    for n in [4,5,6,8,10,12,16,20,24,32]:
        p=(1<<n)|3;T=tuple(tuple(rem(pmul(1<<i,1<<j),p) for j in range(n)) for i in range(n));c=auxiliary_cert(p);assert verify(T,c)
        print(n,len(quotient_cert(p,2)),len(c),blocks(n))
