"""Certified slice-rank lower bounds and curriculum manifests.
No learned performance is claimed. All bounds use actual tensor coefficients.
"""
import math, json, glob, random
from structure import lin, rank, recognize, factor_blocks, rem
from centroid import independent

def axes(T):
    n=len(T)
    return (T,tuple(tuple(T[i][j] for i in range(n)) for j in range(n)),tuple(tuple(sum(((T[i][j]>>k)&1)<<i for i in range(n)) for j in range(n)) for k in range(n)))

def griesmer(k,d):return sum((d+(1<<i)-1)//(1<<i) for i in range(k))

def is_irreducible(p):
    if factor_blocks(p)!=[p]:return False
    d=p.bit_length()-1; a=p;b=sum(1<<(i-1) for i in range(1,d+1,2) if p>>i&1)
    while b:a,b=b,rem(a,b)
    return a==1

def lower_slice(T,seed=0,kmax=6,samples=3):
    rng=random.Random(seed);n=len(T);k=min(kmax,n);best=(0,None)
    for axis,M in enumerate(axes(T)):
        for _ in range(1 if k==n else samples):
            basis=independent([rng.randrange(1,1<<n) for _ in range(4*n)])[:k]
            assert len(basis)==k
            vec=[0]
            for b in basis:vec += [v^b for v in vec]
            ranks=[rank(lin(M,v)) for v in vec[1:]];s=sum(ranks);lb=max((s+(1<<(k-1))-1)//(1<<(k-1)),griesmer(k,min(ranks)))
            if lb>best[0]:best=(lb,dict(axis=axis,basis=basis,rank_sum=s,min_rank=min(ranks)))
    rec=recognize(T,random.Random(seed),tries=48)
    if rec is not None and is_irreducible(rec[0]):
        lb=griesmer(n,n)
        if lb>best[0]:best=(lb,dict(field_modulus=rec[0],coordinates=rec,dimension=n,min_rank=n))
    return best

def gap_reward(cost,base,lb):
    if cost is None:return -1.0
    if cost<lb:raise AssertionError('impossible verified cost')
    if base==lb:return 1.0 if cost==base else -1.0
    return max(-1.0,min(1.0,(base-cost)/(base-lb)))

if __name__=='__main__':
    rows=[r for f in sorted(glob.glob('result_*.json')) for r in json.load(open(f))];out=[]
    for r in rows:
        lb,cert=lower_slice(r['tensor'],r['seed']);lb=max(lb,r['info']['lower_bound'] or 0);base=r['portfolio'];assert lb<=base
        out.append(dict(family=r['family'],n=r['n'],seed=r['seed'],upper=base,lower=lb,gap=base-lb,slice_certificate=cert,stage='solved' if lb==base else 'explore'))
    with open('curriculum.json','w') as f:json.dump(out,f,indent=2)
    print('closed',sum(r['gap']==0 for r in out),'open',sum(r['gap']>0 for r in out),'max gap',max(r['gap'] for r in out),'slice strengthened',sum(r['lower']>(s['info']['lower_bound'] or 0) for r,s in zip(out,rows)))
    for f in dict.fromkeys(r['family'] for r in out):
        q=[r for r in out if r['family']==f];print(f,len(q),sum(r['lower'] for r in q),sum(r['upper'] for r in q))
