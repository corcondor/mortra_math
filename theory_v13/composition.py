"""GF(2)-linear gauge transformations of 2x2 bilinear blocks and exact global fusion.
Inspired by GVQCC #620/#623/#625; standalone research, no DQI paid claims.
"""
from itertools import product, permutations
from functools import lru_cache
from collections import defaultdict
import random

def bits(x):
    while x:
        b=x&-x; yield b.bit_length()-1; x^=b

def xor(xs):
    r=0
    for x in xs:r^=x
    return r

def dot(M,v):return xor(M[i] for i in bits(v))
def mat(A,B):return tuple(xor(B[k*2+j] for k in range(2) if A[i*2+k]) for i in range(2) for j in range(2))
GL=tuple(m for m in product(range(2),repeat=4) if (m[0]*m[3])^(m[1]*m[2]))
I=(1,0,0,1)
def inv(m):return (m[3],m[1],m[2],m[0])
def transform(P,A,Q):
    return tuple(xor(A[k*2+l] for k in range(2) for l in range(2) if P[i*2+k] and Q[l*2+j]) for i in range(2) for j in range(2))

def fuse(ts):
    d=defaultdict(int)
    for a,b,c in ts:
        if a and b and c:d[a,b]^=c
    return tuple(sorted((a,b,c) for (a,b),c in d.items() if c))

def tensor(ts,n):
    d=[0]*(n*n)
    for a,b,c in ts:
        for i in bits(a):
            for j in bits(b):d[i*n+j]^=c
    return tuple(d)

# Output order 00,01,10,11. Minus is XOR in characteristic two.
CLASSICAL=tuple((1<<(2*i+k),1<<(2*k+j),1<<(2*i+j)) for i in range(2) for j in range(2) for k in range(2))
STRASSEN=((9,9,9),(12,1,12),(1,10,10),(8,5,5),(3,8,3),(5,3,8),(10,12,1))
assert tensor(CLASSICAL,4)==tensor(STRASSEN,4)

def gauge(recipe,P,Q,R):
    A=transform(P,(1,2,4,8),inv(Q)); B=transform(Q,(1,2,4,8),inv(R))
    C=tuple(sum((z&1)<<j for j,z in enumerate(transform(inv(P),tuple((1<<j)==(1<<i) for j in range(4)),R))) for i in range(4))
    out=fuse((dot(A,a),dot(B,b),dot(C,c)) for a,b,c in recipe)
    assert tensor(out,4)==tensor(CLASSICAL,4)
    return out

# Fixed, finite local basis family, not a precomputed list of complete programs.
recipes={tuple(sorted(CLASSICAL)):('classical',I,I,I),tuple(sorted(STRASSEN)):('strassen',I,I,I)}
for kind,base in [('strassen',STRASSEN),('classical',CLASSICAL)]:
    for P,Q,R in product(GL,repeat=3):
        r=gauge(base,P,Q,R);recipes.setdefault(r,(kind,P,Q,R))
RECIPES=tuple(recipes);META=tuple(recipes.values());K=len(RECIPES)

@lru_cache(maxsize=200000)
def local(block,k):
    A,B,C=block
    return fuse((dot(A,a),dot(B,b),dot(C,c)) for a,b,c in RECIPES[k])

def cert(blocks,state):return fuse(t for block,k in zip(blocks,state) for t in local(block,k))
def target(blocks,n):
    # Direct matrix-product coefficient oracle, independent of recipe transformations.
    ts=[]
    for A,B,C in blocks:
        for i,j,k in product(range(2),repeat=3):ts.append((A[2*i+k],B[2*k+j],C[2*i+j]))
    return tensor(ts,n)

def case(n,b,kind,seed):
    r=random.Random(seed)
    def form():
        i=r.randrange(n);return (1<<i) if r.random()<.7 else (1<<i)^(1<<r.randrange(n)) or (1<<i)
    def matrix():return tuple(form() for _ in range(4))
    blocks=[];A,B=matrix(),matrix()
    for j in range(b):
        if kind=='independent':A,B=matrix(),matrix()
        elif kind=='shared':
            if j and j%2:A=matrix()
            elif j:B=matrix()
        elif kind=='gauge_orbit':
            P,Q,R=(r.choice(GL) for _ in range(3));A=transform(P,A,inv(Q));B=transform(Q,B,inv(R))
        elif kind=='projected':
            if j%2:A=matrix()
            else:B=matrix()
        elif kind=='repeated_projection':
            if j%3==0:A,B=matrix(),matrix()
        else:raise ValueError(kind)
        C=tuple(form() if kind not in ('projected','repeated_projection') or r.random()>.4 else 0 for _ in range(4))
        if not any(C):C=(1,0,0,0)
        blocks.append((A,B,C))
    return tuple(blocks)

def field_expand(c,kernel,k):
    # Lift word-level linear forms to bit-level masks; arbitrary GF(2)-bilinear kernel.
    return fuse((xor(x<<(i*k) for i in bits(a)),xor(y<<(i*k) for i in bits(b)),xor(z<<(i*k) for i in bits(c0))) for a,b,c0 in c for x,y,z in kernel)

def field_target(T,n,k,mul):
    N=n*k;out=[0]*(N*N)
    for i,j,u,v in product(range(n),range(n),range(k),range(k)):
        z=mul(1<<u,1<<v);out[(i*k+u)*N+j*k+v]=xor(z<<(o*k) for o in bits(T[i*n+j]))
    return tuple(out)
