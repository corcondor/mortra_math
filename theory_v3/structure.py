"""Exact latent quotient-algebra recognition and multiplication certificates over GF(2).
Matrices are tuples of bit-packed columns. A certificate consists of (a,b,c)
triples representing c * parity(a & x) * parity(b & y).
No tensor family labels are passed to the recognizer. No model training claimed.
"""
import argparse, json, random, time
from collections import defaultdict

def xorall(xs):
    s=0
    for x in xs: s^=x
    return s

def mv(cols, x):
    r=0
    while x:
        bit=x&-x; r^=cols[bit.bit_length()-1]; x^=bit
    return r

def trans(cols, mask):
    return sum(((v&mask).bit_count()&1)<<j for j,v in enumerate(cols))

def mm(a,b): return tuple(mv(a,x) for x in b)
def lin(ms,x): return tuple(mv(tuple(m[j] for m in ms),x) for j in range(len(ms[0])))

def rank(cols):
    piv={}
    for v in cols:
        while v:
            j=v.bit_length()-1
            if j in piv: v^=piv[j]
            else: piv[j]=v; break
    return len(piv)

def inverse(cols):
    n=len(cols); piv={}
    for i,v in enumerate(cols):
        mask=1<<i
        while v:
            j=v.bit_length()-1
            if j in piv:
                w,m=piv[j];v^=w;mask^=m
            else: piv[j]=(v,mask);break
        if not v: return None
    ans=[]
    for i in range(n):
        v=1<<i;m=0
        while v:
            w,k=piv[v.bit_length()-1];v^=w;m^=k
        ans.append(m)
    return tuple(ans)

def random_gl(n,rng):
    while True:
        c=tuple(rng.randrange(1,1<<n) for _ in range(n))
        if inverse(c) is not None:return c

def pmul(a,b):
    return xorall(a<<i for i in range(b.bit_length()) if b>>i&1)

def pdiv(a,b):
    assert b
    q=0
    while a.bit_length()>=b.bit_length():
        k=a.bit_length()-b.bit_length();q^=1<<k;a^=b<<k
    return q,a

def rem(a,b): return pdiv(a,b)[1]

def factor_blocks(p):
    """Return pairwise coprime primary-power factors via trial division (small n)."""
    blocks=[];r=p;d=1
    while 2*d<=r.bit_length()-1:
        for q in range(1<<d,1<<(d+1)):
            if 2*d>r.bit_length()-1: break
            power=1
            while r!=1:
                t,s=pdiv(r,q)
                if s: break
                r=t;power=pmul(power,q)
            if power!=1: blocks.append(power)
        d+=1
    if r!=1:blocks.append(r)
    assert r or blocks
    return blocks

def irreducible(n,rng):
    while True:
        p=(1<<n)|rng.randrange(1<<(n-1))*2|1
        if factor_blocks(p)==[p]:
            # Single primary power could be a repeated irreducible; exclude via derivative gcd.
            der=sum(1<<(i-1) for i in range(1,n+1,2) if p>>i&1)
            a,b=p,der
            while b:a,b=b,rem(a,b)
            if a==1:return p

def clean(cert):
    d={}
    for a,b,c in cert:
        if a and b and c: d[(a,b)]=d.get((a,b),0)^c
    return [(a,b,c) for (a,b),c in d.items() if c]

def naive_poly(a,b,w):
    return clean((u,v,w[i+j]) for i,u in enumerate(a) for j,v in enumerate(b))

def kara(a,b,w,adaptive=0):
    n=len(a)
    direct=naive_poly(a,b,w)
    if n<=2:
        if n==1:return direct
        w0,w1,w2=w
        alt=clean([(a[0],b[0],w0^w1),(a[1],b[1],w2^w1),(a[0]^a[1],b[0]^b[1],w1)])
        return min((direct,alt),key=len)
    def W(i):return w[i] if i<len(w) else 0
    k0=(n+1)//2
    best=direct
    for k in range(k0,min(n,k0+3) if adaptive else k0+1):
        m=n-k;aa=a[:k];ab=a[k:];ba=b[:k];bb=b[k:]
        ac=[aa[i]^(ab[i] if i<m else 0) for i in range(k)]
        bc=[ba[i]^(bb[i] if i<m else 0) for i in range(k)]
        d=max(0,adaptive-1)
        alt=clean(kara(aa,ba,[W(i)^W(i+k) for i in range(2*k-1)],d)+kara(ab,bb,[W(i+k)^W(i+2*k) for i in range(2*m-1)],d)+kara(ac,bc,[W(i+k) for i in range(2*k-1)],d))
        if len(alt)<len(best):best=alt
    return best

def quotient_cert(p,adaptive=0):
    n=p.bit_length()-1;a=[1<<i for i in range(n)]
    return kara(a,a,[rem(1<<i,p) for i in range(2*n-1)],adaptive)

def crt_cert(p,adaptive=0):
    n=p.bit_length()-1;blocks=factor_blocks(p)
    if len(blocks)<2:return quotient_cert(p,adaptive)
    terms=[]
    for q in blocks:
        d=q.bit_length()-1;h,r=pdiv(p,q);assert not r
        t=next(t for t in range(1,1<<d) if rem(pmul(h,t),q)==1)
        E=rem(pmul(h,t),p)
        coords=tuple(rem(1<<j,q) for j in range(n))
        a=[trans(coords,1<<i) for i in range(d)]
        terms+=kara(a,a,[rem(pmul(E,1<<i),p) for i in range(2*d-1)],adaptive)
    return clean(terms)

def tensor(p,rng):
    n=p.bit_length()-1;A,B,C=(random_gl(n,rng) for _ in range(3))
    return tuple(tuple(mv(C,rem(pmul(a,b),p)) for b in B) for a in A)

def verify(T, cert):
    n=len(T);out=[[0]*n for _ in range(n)]
    for a,b,c in cert:
        if not (0<a<1<<n and 0<b<1<<n and 0<c<1<<n):return False
        for i in range(n):
            if a>>i&1:
                for j in range(n):
                    if b>>j&1:out[i][j]^=c
    return all(tuple(row)==T[i] for i,row in enumerate(out))

def recognize(T,rng,tries=192,return_trace=False):
    n=len(T)
    # Find an invertible left slice and normalize all slices by its inverse.
    for u in [1<<i for i in range(n)]+[rng.randrange(1,1<<n) for _ in range(tries)]:
        A=lin(T,u);Ai=inverse(A)
        if Ai is not None:break
    else:return None
    L=tuple(mm(M,Ai) for M in T)
    if any(mm(L[i],L[j])!=mm(L[j],L[i]) for i in range(n) for j in range(i)):return None
    # A cyclic operator produces a Krylov coordinate basis.
    for _ in range(tries):
        g=rng.randrange(1,1<<n);G=lin(L,g);v=rng.randrange(1,1<<n)
        cols=[];w=v
        for i in range(n):cols.append(w);w=mv(G,w)
        Pi=inverse(cols)
        if Pi is None:continue
        P=tuple(cols);p=(1<<n)|mv(Pi,w)
        U=tuple(mv(Pi,mv(M,v)) for M in L);V=mm(Pi,A)
        if inverse(U) is None:continue
        # Check entire bilinear coefficient tensor, not just sample evaluations.
        if any(mv(P,rem(pmul(U[i],V[j]),p))!=T[i][j] for i in range(n) for j in range(n)):continue
        rec=(p,U,V,P)
        return (rec,dict(unit=u,generator=g,vector=v)) if return_trace else rec
    return None

def transport(rec,cert):
    p,U,V,P=rec
    return clean((trans(U,a),trans(V,b),mv(P,c)) for a,b,c in cert)

def matrix_rank_factor(cols):
    piv={};basis=[];forms=[]
    for j,v in enumerate(cols):
        coeff=0
        while v:
            k=v.bit_length()-1
            if k in piv:
                w,c=piv[k];v^=w;coeff^=c
            else:
                i=len(basis);basis.append(v);forms.append(0);piv[k]=(v,1<<i);coeff^=1<<i;break
        for i in range(len(basis)):
            if coeff>>i&1:forms[i]|=1<<j
    return list(zip(forms,basis))

def matroid_baseline(T,rng,cap=256):
    """Greedy minimum-weight covector basis, all 3 modes. Exact within this
    class for n<=8; sampled candidates for larger n, with basis always included."""
    n=len(T)
    axes=[T,tuple(tuple(T[i][j] for i in range(n)) for j in range(n)),tuple(tuple(sum(((T[i][j]>>k)&1)<<i for i in range(n)) for j in range(n)) for k in range(n))]
    if (1<<n)-1<=cap:vs=list(range(1,1<<n))
    else:vs=sorted(set([1<<i for i in range(n)]+rng.sample(range(1,1<<n),cap)))
    best=None
    for axis,M in enumerate(axes):
        mats=[(rank(L),u,L) for u in vs for L in [lin(M,u)]]
        selected=[];slices=[];piv={}
        for _,u,L in sorted(mats):
            v=u
            while v:
                k=v.bit_length()-1
                if k in piv:v^=piv[k]
                else:
                    piv[k]=v;selected.append(u);slices.append(L);break
            if len(selected)==n:break
        inv=inverse(selected);cert=[]
        for i,L in enumerate(slices):
            a=trans(inv,1<<i)
            for b,c in matrix_rank_factor(L):
                cert.append((a,b,c) if axis==0 else ((b,a,c) if axis==1 else (c,b,a)))
        assert verify(T,cert)
        if best is None or len(cert)<len(best):best=cert
    return best

def run(args):
    rng=random.Random(args.seed);rows=[];start=time.perf_counter()
    for n in args.dims:
        families={'field':irreducible(n,rng),'truncated':1<<n,'cyclic':(1<<n)|1,'mixed':pmul(irreducible(n//2,rng),irreducible(n-n//2,rng))}
        for family,p in families.items():
            for case in range(args.cases):
                # Independent masks; vary mixed modulus between cases.
                if family=='mixed':
                    d=max(1,n//2-1);q=irreducible(d,rng);s=irreducible(n-d,rng)
                    while s==q:s=irreducible(n-d,rng)
                    p=pmul(q,s)
                T=tensor(p,rng)
                t=time.perf_counter();base=matroid_baseline(T,rng,max(args.cap,(1<<n)-1) if n<=args.exact_through else args.cap);bt=time.perf_counter()-t
                t=time.perf_counter();rec=recognize(T,rng);ct=time.perf_counter()-t
                if rec:
                    k=transport(rec,quotient_cert(rec[0]));c=transport(rec,crt_cert(rec[0]));a=transport(rec,quotient_cert(rec[0],2));ac=transport(rec,crt_cert(rec[0],2));assert all(verify(T,z) for z in (k,c,a,ac))
                    best=min((base,k,c,a,ac),key=len)
                else:k=c=a=ac=best=base
                assert verify(T,best)
                rows.append(dict(n=n,family=family,case=case,p=p,recognized=bool(rec),recovered_p=rec[0] if rec else None,base=len(base),karatsuba=len(k),crt=len(c),adaptive=len(a),adaptive_crt=len(ac),best=len(best),base_seconds=bt,recognize_seconds=ct,tensor=T,certificate=best))
            last=rows[-args.cases:]
            print(f'{n:2} {family:10} recognized {sum(x["recognized"] for x in last)}/{len(last)} basis {sum(x["base"] for x in last)} -> {sum(x["best"] for x in last)}',flush=True)
    controls=[]
    for n in args.dims:
        for _ in range(args.controls):
            T=tuple(tuple(rng.randrange(1<<n) for j in range(n)) for i in range(n))
            rec=recognize(T,rng);controls.append(dict(n=n,recognized=bool(rec)))
    out=dict(config=vars(args),rows=rows,controls=controls,seconds=time.perf_counter()-start)
    with open(args.output,'w') as f:json.dump(out,f,separators=(',',':'))
    print('total',len(rows),'recognized',sum(x['recognized'] for x in rows),'controls accepted',sum(x['recognized'] for x in controls),'elapsed',out['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dims',nargs='+',type=int,default=[4,8,12,16]);p.add_argument('--cases',type=int,default=8);p.add_argument('--controls',type=int,default=8);p.add_argument('--seed',type=int,default=20261202);p.add_argument('--cap',type=int,default=256);p.add_argument('--exact-through',type=int,default=8);p.add_argument('--output',default='results.json');run(p.parse_args())
