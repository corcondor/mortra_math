"""MORTRA-Math V8 intrinsic subspaces + V9 rank extraction + V7 moving frames.
Python 3.10+. Square GF(2) tensors, exact integer bit operations.
"""
import itertools, random, collections, hashlib, json
from dataclasses import dataclass

def bits(x):
    while x:
        b=x&-x; yield b.bit_length()-1; x^=b

def xor(xs):
    z=0
    for x in xs:z^=x
    return z

def basis(xs):
    p={}; out=[]
    for v in xs:
        x=v
        while x:
            j=x.bit_length()-1
            if j in p:x^=p[j]
            else:p[j]=x;out.append(v);break
    return out

def span(B):
    s=[0]
    for v in B:s += [u^v for u in s]
    return s

def outer(a,b,n):return xor(b<<(i*n) for i in bits(a))
def factor(M,n):
    rows=[]; left=[]; piv={}; mask=(1<<n)-1
    for i in range(n):
        v=(M>>(i*n))&mask; t=0
        while v:
            k=v.bit_length()-1
            if k in piv:
                j=piv[k];v^=rows[j];t^=1<<j
            else:
                j=len(rows);piv[k]=j;rows.append(v);left.append(0);t^=1<<j;break
        for j in bits(t):left[j]|=1<<i
    return list(zip(left,rows))
def rank(M,n):return len(factor(M,n))
def canon(c):
    count=collections.Counter(map(tuple,c));return tuple(sorted(t for t,k in count.items() if k%2))
def tensor(c,n):
    # independent of slice factorization; n*n output masks, all n^3 coefficients
    T=[0]*(n*n)
    for a,b,z in c:
        assert all(type(x) is int and 0<x<1<<n for x in (a,b,z))
        for i in bits(a):
            for j in bits(b):T[i*n+j]^=z
    return tuple(T)
def groups(c,k,n):
    g={}
    for t in c:g[t[k]]=g.get(t[k],0)^outer(t[(k+1)%3],t[(k+2)%3],n)
    return {u:m for u,m in g.items() if m}
def build(g,k,n):
    out=[]
    for u,m in g.items():
        for a,b in factor(m,n):
            t=[0]*3;t[k]=u;t[(k+1)%3]=a;t[(k+2)%3]=b;out.append(tuple(t))
    return canon(out)
def factors(c,k,n):
    g=groups(c,k,n);return list(dict.fromkeys(t[k] for t in c if t[k] in g))
def mv(B,x):return xor(B[i] for i in bits(x))
def coordinates(B):return {x:i for i,x in enumerate(span(B))}
def chart(c,n):
    B=[basis([t[k] for t in c]+[1<<i for i in range(n)]) for k in range(3)]
    C=[coordinates(b) for b in B]
    return canon(tuple(C[k][t[k]] for k in range(3)) for t in c),B
def unchart(c,B):return canon(tuple(mv(B[k],t[k]) for k in range(3)) for t in c)
# V8 encoder/decoder: first occurrence factor indices, independent basis, same subspace.
def decode_subspace(c,n,k,ids):
    fs=factors(c,k,n)
    if not 1<=len(ids)<=4 or len(set(ids))!=len(ids) or any(type(i)!=int or not 0<=i<len(fs) for i in ids):return None
    B=[fs[i] for i in ids]
    if len(basis(B))!=len(B):return None
    return basis(sorted(span(B)[1:]))
def encode_subspace(c,n,k,B):
    W=set(span(B)[1:]); sel=[];ids=[]
    for i,x in enumerate(factors(c,k,n)):
        if x in W and len(basis(sel+[x]))>len(sel):sel.append(x);ids.append(i)
        if len(sel)==len(B):break
    return ids if set(span(sel))==set(span(B)) else None

def subspace(g,B,n):
    V=span(B); coord={x:i for i,x in enumerate(V)};members=g.keys()&coord.keys();d=len(B)
    M=[xor(g[u] for u in members if coord[u]>>j&1) for j in range(d)]
    M=span(M); D=basis(l for _,l in sorted((rank(M[l],n),l) for l in range(1,1<<d)))
    dual={sum(((l&z).bit_count()&1)<<j for j,l in enumerate(D)):V[z] for z in range(1<<d)}
    h={u:m for u,m in g.items() if u not in members}
    h.update({dual[1<<j]:M[l] for j,l in enumerate(D) if M[l]});return h

STOP={'op':'stop'}
def apply(c,n,a,strict=False):
    if a==STOP:return c
    if not isinstance(a,dict):return None
    k=a.get('axis');op=a.get('op')
    if type(k)!=int or not 0<=k<3:return None
    g=groups(c,k,n)
    if op=='regroup' and set(a)=={'op','axis'}:pass
    elif op=='subspace' and set(a)=={'op','axis','ids'}:
        if not isinstance(a['ids'],list):return None
        B=decode_subspace(c,n,k,a['ids'])
        if B is None:return None
        g=subspace(g,B,n)
    elif op=='extract' and set(a)=={'op','axis','ids','a','b'}:
        ids=a['ids'];fs=factors(c,k,n);x,y=a['a'],a['b']
        if not isinstance(ids,list) or not 2<=len(ids)<=len(fs) or any(type(i)!=int or not 0<=i<len(fs) for i in ids) or len(set(ids))!=len(ids):return None
        if any(type(i)!=int or not 0<i<1<<n for i in (x,y)):return None
        us=[fs[i] for i in ids];X=outer(x,y,n)
        if not all(rank(g[u]^X,n)==rank(g[u],n)-1 for u in us):return None
        for u in us:g[u]^=X
        w=xor(us)
        if w:g[w]=g.get(w,0)^X
    else:return None
    d=build(g,k,n)
    if d==c or len(d)>len(c) or (strict and len(d)==len(c)):return None
    assert tensor(d,n)==tensor(c,n), 'coefficient mismatch'
    return d

@dataclass
class Candidate:
    action:dict
    state:tuple|None
    feature:list
    legal:bool

def features(c,d,n,a,depth,horizon):
    k=a.get('axis',0);op=a['op'];v=d if d is not None else c
    return [float(op=='stop'),float(op=='regroup'),float(op=='subspace'),float(op=='extract'),k/2, (len(c)-len(v))/max(1,len(c)), (len(c)-len(v))/4, len(c)/(n*n),len(v)/(n*n),sum(x.bit_count() for t in v for x in t)/max(1,3*n*len(v)),len(set(t[k] for t in v))/max(1,len(v)),len(a.get('ids',[]))/8,depth/horizon]

def proposals(c,n,seed,budget,depth,horizon,visited,strict=False):
    """Exactly budget raw slots (including invalid/duplicate); STOP free."""
    assert budget>=3
    rng=random.Random(seed); out=[]; stats=collections.Counter(proposal_slots=budget);seen=set()
    G=[groups(c,k,n) for k in range(3)]; F=[factors(c,k,n) for k in range(3)]
    D=[]
    for g,fs in zip(G,F):
        desc=[]
        for u in fs:
            f=factor(g[u],n);l,r=zip(*f);desc.append((coordinates(l),coordinates(r)))
        D.append(desc)
    pairs=[]
    for k in range(3):
        pp=list(itertools.combinations(range(len(F[k])),2));rng.shuffle(pp)
        pp.sort(key=lambda ij:-min(len(D[k][ij[0]][0]),len(D[k][ij[1]][0])))
        pairs.append(iter(pp))
    def extract(k):
        ij=next(pairs[k],None)
        if ij is None:return {'op':'extract','axis':k,'ids':[],'a':0,'b':0}
        i,j=ij;A,B=D[k][i],D[k][j];stats['pair_probes']+=1
        aa=sorted((A[0].keys()&B[0].keys())-{0});bb=sorted((A[1].keys()&B[1].keys())-{0});rng.shuffle(aa);rng.shuffle(bb)
        for x in aa[:8]:
            for y in bb[:8]:
                stats['witness_probes']+=1
                if (A[0][x]&A[1][y]).bit_count()%2 and (B[0][x]&B[1][y]).bit_count()%2:
                    ids=[q for q,(L,R) in enumerate(D[k]) if x in L and y in R and (L[x]&R[y]).bit_count()%2]
                    return {'op':'extract','axis':k,'ids':ids,'a':x,'b':y}
        return {'op':'extract','axis':k,'ids':[],'a':0,'b':0}
    for i in range(budget):
        k=i%3 if i<3 else (i-3)//2%3
        if i<3:a={'op':'regroup','axis':k}
        elif (i-3)%2==0:
            fs=F[k];d=min(len(fs),2+(i//6)%3);ids=rng.sample(range(len(fs)),d) if d else []
            a={'op':'subspace','axis':k,'ids':ids}
        else:a=extract(k)
        key=json.dumps(a,sort_keys=True);d=None
        if key not in seen:
            d=apply(c,n,a,strict);seen.add(key);stats['unique_attempts']+=1
        ok=d is not None and d not in visited
        if ok:stats['legal']+=1;stats['coefficients_checked']+=n**3
        if d is not None and not ok:stats['visited_rejects']+=1;stats['coefficients_checked']+=n**3
        out.append(Candidate(a,d,features(c,d,n,a,depth,horizon),ok))
    out.append(Candidate(STOP,c,features(c,c,n,STOP,depth,horizon),True));return out,stats

# V7 moving-frame synthesis, exact restore and dual output-frame direction.
def compile_frames(c,n,seed=0,randomized=False):
    rng=random.Random(seed);B=[[1<<i for i in range(n)] for _ in range(3)];C=[[t[k] for t in c] for k in range(3)];left=list(range(len(c)));g=[];actions=[]
    def shear(k,i,j):
        g.append(('CX',k*n+(i if k==2 else j),k*n+(j if k==2 else i)));B[k][i]^=B[k][j]
    while left:
        order=sorted(left,key=lambda i:(sum(C[k][i].bit_count() for k in range(3)),i));i=rng.choice(order[:min(3,len(order))]) if randomized else order[0];left.remove(i);piv=[]
        for k in range(3):
            v=C[k][i];ps=list(bits(v));assert ps
            def score(p):
                delta=v^(1<<p);return (.05*sum((C[k][j]^delta).bit_count()-C[k][j].bit_count() for j in left if C[k][j]>>p&1)+(.05+.5/(1+len(left)))*(c[i][k].bit_count()-B[k][p].bit_count()),p)
            p=min(ps,key=score);piv.append(p);delta=v^(1<<p)
            for j in bits(delta):shear(k,p,j)
            assert B[k][p]==c[i][k]
            for j in left:
                if C[k][j]>>p&1:C[k][j]^=delta
        actions.append([i,*piv]);g.append(('CCX',piv[0],n+piv[1],2*n+piv[2]))
    for k in range(3):
        for i in range(n):
            if not B[k][i]>>i&1:shear(k,i,next(j for j in range(i+1,n) if B[k][j]>>i&1))
            for j in range(n):
                if j!=i and B[k][j]>>i&1:shear(k,j,i)
        assert B[k]==[1<<i for i in range(n)]
    return g,actions

def verify_circuit(g,n,target):
    # ANF interpreter: input x/y/z linear monomials plus all xy terms.
    s=[1<<i for i in range(3*n)]
    for gate in g:
        if gate[0]=='CX':_,a,b=gate;s[b]^=s[a]
        elif gate[0]=='CCX':
            _,a,b,c=gate;assert a<n and n<=b<2*n and 2*n<=c<3*n
            assert s[a]>>n==0 and s[b]&~(((1<<n)-1)<<n)==0
            s[c]^=xor(1<<(3*n+i*n+j-n) for i in bits(s[a]) for j in bits(s[b]))
        else:raise ValueError(gate)
    assert s[:2*n]==[1<<i for i in range(2*n)]
    for k in range(n):assert s[2*n+k]==(1<<(2*n+k))^xor(1<<(3*n+i) for i,z in enumerate(target) if z>>k&1)
    return {'ccx':sum(gate[0]=='CCX' for gate in g),'cx':sum(gate[0]=='CX' for gate in g),'width':3*n}
