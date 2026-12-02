import argparse, json, random, time
from structure import *
from centroid import legacy, solve

def quotient(p):
    n=p.bit_length()-1;return tuple(tuple(rem(pmul(1<<i,1<<j),p) for j in range(n)) for i in range(n))
def squarezero(n):
    return tuple(tuple((1<<j) if i==0 else ((1<<i) if j==0 else 0) for j in range(n)) for i in range(n))
def matrix2():
    return tuple(tuple((1<<(2*(i//2)+j%2)) if i%2==j//2 else 0 for j in range(4)) for i in range(4))
def alternating():return ((0,4,2),(4,0,1),(2,1,0))
def direct_sum(ts):
    n=sum(len(t) for t in ts);out=[[0]*n for _ in range(n)];o=0
    for T in ts:
        for i,row in enumerate(T):
            for j,z in enumerate(row):out[o+i][o+j]=z<<o
        o+=len(T)
    return tuple(map(tuple,out))
def disguise(T,rng):
    n=len(T);A,B,C=[random_gl(n,rng) for _ in range(3)]
    return tuple(tuple(mv(C,mv(lin(T,a),b)) for b in B) for a in A)
def make(f,n,r):
    if f=='repeated_GF4':return direct_sum([quotient(7)]*(n//2))
    if f=='square_zero':return squarezero(n)
    if f=='mixed_local':return direct_sum([squarezero(n-4),quotient(7),quotient(7)])
    if f=='matrix_blocks':return direct_sum([matrix2()]*(n//4))
    if f=='alternating_blocks':return direct_sum([alternating()]*(n//3))
    if f=='monogenic':return quotient(irreducible(n,r))
    if f=='random':return tuple(tuple(r.randrange(1<<n) for _ in range(n)) for _ in range(n))
    raise ValueError(f)
FAMILIES={'repeated_GF4':[8,12,16],'square_zero':[8,12,16],'mixed_local':[8,12,16],'matrix_blocks':[8,12,16],'alternating_blocks':[6,9,12],'monogenic':[8,12,16],'random':[8,12,16]}
def verify_independent(T,cert):
    n=len(T);target=0;actual=0
    for i,row in enumerate(T):
        for j,z in enumerate(row):target|=z<<(n*(i*n+j))
    for a,b,c in cert:
        assert 0<a<1<<n and 0<b<1<<n and 0<c<1<<n
        term=0
        for j in range(n):
            if b>>j&1:term|=c<<(j*n)
        for i in range(n):
            if a>>i&1:actual^=term<<(i*n*n)
    return target==actual

def run(seed,cases,output):
    r=random.Random(seed);rows=[]
    for f,ns in FAMILIES.items():
        for n in ns:
            for j in range(cases):
                T=disguise(make(f,n,r),r);s=r.randrange(1<<32);cap=255
                t=time.perf_counter();base,recognized=legacy(T,s,cap);bt=time.perf_counter()-t
                t=time.perf_counter();new,info=solve(T,s,cap);nt=time.perf_counter()-t
                assert verify_independent(T,base) and verify_independent(T,new)
                chosen=min((base,new),key=len);lb=info['lower_bound'];assert lb is None or lb<=len(chosen)
                rows.append(dict(family=f,n=n,case=j,seed=s,legacy=len(base),legacy_recognized=recognized,new=len(new),portfolio=len(chosen),info=info,optimal=lb is not None and lb==len(chosen),legacy_seconds=bt,new_seconds=nt,tensor=T,legacy_certificate=base,centroid_certificate=new))
            print(seed,f,n,'legacy',sum(a['legacy'] for a in rows[-cases:]),'new',sum(a['portfolio'] for a in rows[-cases:]),'blocks',[len(a['info']['blocks']) for a in rows[-cases:]],'optimal',sum(a['optimal'] for a in rows[-cases:]),flush=True)
            with open(output,'w') as fh:json.dump(rows,fh,separators=(',',':'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=20261240);p.add_argument('--cases',type=int,default=2);p.add_argument('--output',default='results.json');a=p.parse_args();run(a.seed,a.cases,a.output)
