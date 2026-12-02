"""Exact GF(2) centroid decomposition and local multiplication certificates.
A tensor is T[i][j] = output bitmask; all three spaces have equal dimension.
No family labels or hidden basis maps enter the solver.
"""
from structure import mv,mm,lin,trans,rank,inverse,clean,verify,matroid_baseline,recognize,transport,quotient_cert,crt_cert,xorall
from eval_crt import auxiliary_cert
import random

def kernel(rows):
    piv={}
    for row in rows:
        while row:
            k=row.bit_length()-1
            if k in piv: row^=piv[k]
            else: piv[k]=row;break
    return piv

def nullspace(rows,nvars):
    piv=kernel(rows)
    ans=[]
    for j in range(nvars):
        if j in piv:continue
        v=1<<j
        for k,row in sorted(piv.items()):
            if (row&v).bit_count()&1:v|=1<<k
        ans.append(v)
    return ans

def cols(code,n):
    return tuple((code>>(n*i))&((1<<n)-1) for i in range(n))
def enc(A,n):return sum(c<<(i*n) for i,c in enumerate(A))
def triple(code,n):return tuple(cols(code>>(s*n*n),n) for s in range(3))
def triple_enc(tr,n):return sum(enc(a,n)<<(s*n*n) for s,a in enumerate(tr))
def idmat(n):return tuple(1<<i for i in range(n))
def addmat(A,B):return tuple(a^b for a,b in zip(A,B))
def independent(xs):
    piv={};ans=[]
    for x in xs:
        v=x
        while v:
            k=v.bit_length()-1
            if k in piv:v^=piv[k]
            else:piv[k]=v;ans.append(x);break
    return tuple(ans)
def coord_basis(B,n):
    # inverse of extension to full basis; first len(B) coordinates are projection.
    P=independent(list(B)+list(idmat(n)));assert len(P)==n
    I=inverse(P);return tuple(x&((1<<len(B))-1) for x in I)

def centroid(T):
    n=len(T);N=n*n
    # A[i] is image of e_i, B[j] of e_j, C[h] of output e_h.
    left=[[sum(((T[h][j]>>k)&1)<<h for h in range(n)) for k in range(n)] for j in range(n)]
    right=[[sum(((T[i][h]>>k)&1)<<h for h in range(n)) for k in range(n)] for i in range(n)]
    def equations():
        for i in range(n):
            for j in range(n):
                z=T[i][j]
                for k in range(n):
                    c=sum(((z>>h)&1)<<(2*N+h*n+k) for h in range(n))
                    yield (left[j][k]<<(i*n))^c
                    yield (right[i][k]<<(N+j*n))^c
    return nullspace(equations(),3*N)

def concise(T):
    n=len(T)
    return (rank(xorall(T[i][j]<<(n*j) for j in range(n)) for i in range(n))==n
            and rank(xorall(T[i][j]<<(n*i) for i in range(n)) for j in range(n))==n
            and rank(c for row in T for c in row)==n)

def idempotents(T):
    n=len(T);I=triple_enc((idmat(n),)*3,n)
    if not concise(T):return None,[(idmat(n),)*3]
    Z=centroid(T)
    # Centroid is commutative for concise tensors, so squaring minus identity is linear.
    sq=[triple_enc(tuple(mm(A,A) for A in triple(z,n)),n)^z for z in Z]
    fixed=nullspace((sum(((a>>k)&1)<<i for i,a in enumerate(sq)) for k in range(3*n*n)),len(Z))
    es=[triple(xorall(Z[i] for i in range(len(Z)) if v>>i&1),n) for v in fixed]
    blocks=[triple(I,n)]
    for e in es:
        new=[]
        for b in blocks:
            p=tuple(mm(A,B) for A,B in zip(e,b));q=tuple(addmat(A,B) for A,B in zip(b,p))
            for r in (p,q):
                if any(any(A) for A in r):new.append(r)
        blocks=new
    assert len(blocks)==len(es)
    return len(Z),blocks

def restrict(T,projectors):
    n=len(T);U,V,W=map(independent,projectors)
    # May have rectangular blocks; keep these for possible future rectangular solver.
    Wi=coord_basis(W,n)
    S=tuple(tuple(mv(Wi,mv(lin(T,u),v)) for v in V) for u in U)
    return S,mm(coord_basis(U,n),projectors[0]),mm(coord_basis(V,n),projectors[1]),W

def transport_general(cert,U,V,W):return clean((trans(U,a),trans(V,b),mv(W,c)) for a,b,c in cert)

def normalized(T,rng):
    """Recover unital associative algebra by a principal isotopy; independently verify."""
    n=len(T);I=idmat(n);TT=tuple(tuple(T[i][j] for i in range(n)) for j in range(n))
    def find(M):
        cand=list(I)+([rng.randrange(1,1<<n) for _ in range(64)] if n>8 else list(range(1,1<<n)))
        for x in cand:
            A=lin(M,x);Ai=inverse(A)
            if Ai is not None:return x,A,Ai
        return None
    l,r=find(T),find(TT)
    if l is None or r is None:return None
    u,L,Li=l;v,R,Ri=r;e=mv(L,v)
    S=tuple(tuple(mv(lin(T,x),y) for y in Li) for x in Ri)
    if lin(S,e)!=I or tuple(mv(M,e) for M in S)!=I:return None
    if any(mm(S[i],S[j])!=lin(S,S[i][j]) for i in range(n) for j in range(n)):return None
    return S,e,R,L

def sqzero(S,e):
    n=len(S);rad=nullspace((sum(((mv(S[i],1<<i)>>k)&1)<<i for i in range(n)) for k in range(n)),n)
    if len(rad)!=n-1 or any(mv(lin(S,u),v) for u in rad for v in rad):return None
    B=(e,)+tuple(rad);Bi=inverse(B)
    if Bi is None:return None
    a=trans(Bi,1);cert=[(a,a,e)]
    for j,v in enumerate(rad,1):
        b=trans(Bi,1<<j);cert.extend([(a,b,v),(b,a,v)])
    assert verify(S,cert)
    return cert

def mat2(S,e):
    """Recover matrix units, then the 7-term Strassen algorithm (over GF2)."""
    if len(S)!=4:return None
    # Find primitive orthogonal idempotents p,q; nonzero off-diagonal matrix units.
    mult=lambda a,b:mv(lin(S,a),b)
    for p in range(1,16):
        if p==e or mult(p,p)!=p:continue
        q=e^p
        for a in range(1,16):
            if mult(p,a)!=a or mult(a,q)!=a:continue
            for b in range(1,16):
                if mult(q,b)!=b or mult(b,p)!=b or mult(a,b)!=p or mult(b,a)!=q:continue
                P=(p,a,b,q);Pi=inverse(P)
                if Pi is None:continue
                # Row-major [a,b,c,d] entries; standard Strassen, +/- coincide.
                c=[(9,9,9),(12,1,12),(1,10,10),(8,5,5),(3,8,3),(5,3,8),(10,12,1)]
                z=transport_general(c,Pi,Pi,P)
                if verify(S,z):return z
    return None

def alternating3(T):
    """Recover an alternating 3-dimensional multiplication tensor without a unit."""
    if len(T)!=3:return None
    n=3
    def mask(i,k):return sum(((T[i][h]>>k)&1)<<h for h in range(3))
    eq=[]
    for i in range(3):
        for k in range(3):eq.append(mask(i,k)<<(3*i))
        for j in range(i):
            for k in range(3):eq.append((mask(i,k)<<(3*j))^(mask(j,k)<<(3*i)))
    Z=nullspace(eq,9)
    for bits in range(1,1<<len(Z)):
        B=cols(mv(Z,bits),3);Bi=inverse(B)
        if Bi is None:continue
        P=(mv(T[1],B[2]),mv(T[2],B[0]),mv(T[0],B[1]))
        if inverse(P) is None:continue
        c=[(1,2,3),(4,7,6),(5,6,7),(6,5,4),(7,4,5)]
        z=transport_general(c,idmat(3),Bi,P)
        if verify(T,z):return z
    return None

def legacy(T,seed,cap=128,views=3):
    r=random.Random(seed);base=clean(matroid_baseline(T,random.Random(seed),cap=cap));best=base;seen=set()
    for _ in range(views*3):
        rec=recognize(T,r,tries=48)
        if rec is None:break
        if rec[0] in seen:continue
        seen.add(rec[0]);p=rec[0]
        for c in [quotient_cert(p,0),quotient_cert(p,2),crt_cert(p,0),crt_cert(p,2)]+[auxiliary_cert(p,k) for k in range(6)]:
            cc=transport(rec,c);assert verify(T,cc)
            if len(cc)<len(best):best=cc
        if len(seen)==views:break
    return best,bool(seen)

def solve(T,seed,cap=128):
    n=len(T);d,blocks=idempotents(T);cert=[];logs=[];t=0;proved=True
    for i,P in enumerate(blocks):
        S,U,V,W=restrict(T,P);m=len(S);dims=(m,len(S[0]),len(W))
        if len(set(dims))!=1:
            # General rectangular block: canonical coefficient certificate.
            c=clean((1<<j,1<<k,z) for j,row in enumerate(S) for k,z in enumerate(row));method='rectangular';proved=False
        else:
            c,_=legacy(S,seed+i,cap=cap);method='legacy';norm=normalized(S,random.Random(seed+i))
            if norm:
                A,e,R,L=norm; t+=1
                for fn in (sqzero,mat2):
                    cand=fn(A,e)
                    if cand is not None:
                        cand=transport_general(cand,R,L,idmat(m));assert verify(S,cand)
                        if len(cand)<=len(c):c=cand;method=fn.__name__
                # A single centroid component can be a noncommutative algebra with >1 simple quotient?
                # Do not infer number of maximal ideals for arbitrary noncommutative algebra.
                if not all(A[j][k]==A[k][j] for j in range(m) for k in range(m)) and method!='mat2':proved=False
            else:proved=False
            cand=alternating3(S)
            if cand is not None and len(cand)<len(c):c=cand;method='alternating3'
            assert verify(S,c)
        cert+=transport_general(c,U,V,W);logs.append(dict(dims=dims,method=method,cost=len(c)))
    cert=clean(cert);assert verify(T,cert)
    return cert,dict(centroid_dim=d,blocks=logs,lower_bound=2*n-t if proved else None)
