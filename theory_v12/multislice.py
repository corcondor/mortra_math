"""Exact GF(2) simultaneous downdate counting and maximal compatible extraction."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'theory_v11'))
from env import *
import time,pathlib

def solve_affine(rows,q):
    p={}
    for v,b in rows:
        while v:
            j=v.bit_length()-1
            if j in p:w,c=p[j];v^=w;b^=c
            else:p[j]=(v,b);break
        else:
            if b:return None
    def back(x,homogeneous):
        for j,(v,b) in sorted(p.items()):
            if ((v&x).bit_count()%2)!=(0 if homogeneous else b):x^=1<<j
        return x
    return len(p),back(0,False),[back(1<<j,True) for j in range(q) if j not in p]

def desc(M,n):return tuple(coordinates(B) for B in zip(*factor(M,n)))
def pairing_forms(ds):
    U=basis(sorted(set.intersection(*(set(L) for L,R in ds))))
    V=basis(sorted(set.intersection(*(set(R) for L,R in ds))))
    if len(U)>len(V):U,V=V,U;ds=[(R,L) for L,R in ds]
    forms=[[sum(((L[u]&R[v]).bit_count()%2)<<j for j,v in enumerate(V)) for u in U] for L,R in ds]
    return U,V,forms

def count_affine(ds):
    U,V,forms=pairing_forms(ds);q=len(V);total=0;systems=0
    for x in range(1,1<<len(U)):
        rows=[(mv(P,x),1) for P in forms];r=solve_affine(rows,q);systems+=1
        if r is not None:total+=1<<(q-r[0])
    return total,systems

def count_character(ds):
    U,V,forms=pairing_forms(ds);p,q=len(U),len(V);ans=0
    for mask in range(1<<len(forms)):
        H=[xor(forms[i][j] for i in bits(mask)) for j in range(p)]
        ans+=(-1 if mask.bit_count()%2 else 1)*(1<<(p+q-len(basis(H))))
    assert ans>=0 and ans%(1<<len(forms))==0
    return ans>>len(forms)

def extract_cost(g,sub,X,n):
    h=dict(g)
    for u in sub:h[u]^=X
    w=xor(sub)
    if w:h[w]=h.get(w,0)^X
    return sum(rank(M,n) for M in h.values())

def verify(seed=202612041201,trials=1500):
    rng=random.Random(seed);stats=collections.Counter();start=time.perf_counter()
    for i in range(trials):
        n=2+i%5;k=2+(i//5)%5;g={}
        for u in rng.sample(range(1,1<<n),min(k,(1<<n)-1)):
            g[u]=rng.randrange(1,1<<(n*n))
        ds=[desc(M,n) for M in g.values()];U=set.intersection(*(set(L) for L,R in ds));V=set.intersection(*(set(R) for L,R in ds));rs={u:rank(M,n) for u,M in g.items()}
        actual=0
        for a in U-{0}:
            for b in V-{0}:
                X=outer(a,b,n);actual+=all(rank(M^X,n)==rs[u]-1 for u,M in g.items());stats['direct_pairs']+=1
        c,sys=count_affine(ds);assert c==count_character(ds)==actual
        stats['multi_slice_count_checks']+=1;stats['affine_systems']+=sys;stats['witnesses']+=c;stats[f'm_{len(ds)}']+=1
        for _ in range(4):
            a=rng.randrange(1,1<<n);b=rng.randrange(1,1<<n);X=outer(a,b,n)
            D=[u for u,M in g.items() if rank(M^X,n)==rs[u]-1]
            if not D:continue
            best=extract_cost(g,D,X,n);stats['maximal_set_checks']+=1
            for j in range(len(D)+1):
                for s in itertools.combinations(D,j):
                    assert best<=extract_cost(g,s,X,n);stats['subset_checks']+=1
    g={i:sum(1<<(j*4+j) for j in range(4)) for i in range(1,7)};ds=[desc(M,4) for M in g.values()];c,s=count_affine(ds);assert c==count_character(ds)==120
    return dict(seed=seed,trials=trials,stats=dict(stats),six_slice_identity_witnesses=c,seconds=time.perf_counter()-start,mismatches=0)

if __name__=='__main__':
    r=verify();pathlib.Path('multislice_results.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
