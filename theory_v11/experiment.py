"""V10 generator and exact circuit-check helpers used by V11."""
import argparse, pathlib, json, random, hashlib, collections, time, math
from env import *
P=pathlib.Path(__file__).parent
SEEDS=[20261204031,20261204032,20261204033]; TRAIN=20261204011; TEST=20261204019
HORIZON=4; SLOTS=24

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def jsonl(p,rows):p.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows))
def read(p):return [json.loads(x) for x in p.read_text().splitlines()]
def rand_basis(n,rng):
    B=[1<<i for i in range(n)]
    for _ in range(n*5):i,j=rng.sample(range(n),2);B[i]^=B[j]
    return B

def make_case(n,f,rng):
    q=lambda:rng.randrange(1,1<<n)
    if f=='random_rank':c=[(q(),q(),q()) for _ in range(2*n)]
    elif f=='latent_rank':
        a=[q() for _ in range(n)];b=[q() for _ in range(n)];c=[(rng.choice(a),rng.choice(b),q()) for _ in range(2*n)]
    elif f=='cyclic':c=[(1<<i,1<<j,1<<((i+j)%n)) for i in range(n) for j in range(n)]
    elif f=='truncated':c=[(1<<i,1<<j,1<<(i+j)) for i in range(n) for j in range(n-i)]
    elif f=='block_mm':c=[(1<<(o+2*i+k),1<<(o+2*k+j),1<<(o+2*i+j)) for o in (0,4) for i in range(2) for j in range(2) for k in range(2)]+[(1<<i,1<<i,1<<i) for i in range(8,n)]
    elif f=='banded':c=[(1<<i,1<<((i+j)%n),1<<((i+2*j)%n)) for i in range(n) for j in range(3)]
    else:raise ValueError(f)
    T=tensor(c,n)
    for _ in range(n+2):
        j=rng.randrange(len(c));t=list(c.pop(j));k=rng.randrange(3);u=q()
        while u==t[k]:u=q()
        a=t.copy();b=t.copy();a[k]=u;b[k]^=u;c.extend([tuple(a),tuple(b)])
    c=canon(c);assert tensor(c,n)==T
    B=[rand_basis(n,rng) for _ in range(3)];c=[tuple(mv(B[k],t[k]) for k in range(3)) for t in c];rng.shuffle(c);return c

def freeze(out,train,test):
    allkeys=set();info={};sets={}
    for split,count,seed,dims,fams in [('train',train,TRAIN,[4,5,6,7],['random_rank','latent_rank','cyclic','truncated']),('eval',test,TEST,[8,9,10],['random_rank','latent_rank','cyclic','truncated','block_mm','banded'])]:
        rng=random.Random(seed);rows=[]
        for i in range(count):
            n=dims[i%len(dims)];f=fams[(i//len(dims))%len(fams)];c=make_case(n,f,rng);intr,B=chart(c,n);T=tensor(c,n);assert tensor(unchart(intr,B),n)==T
            key=(n,tensor(intr,n));assert key not in allkeys;allkeys.add(key)
            rows.append(dict(id=i,n=n,family=f,initial=c,intrinsic=intr,frame=B,target=T,canonical_tensor_sha256=hashlib.sha256(str(key).encode()).hexdigest()))
        path=out/(split+'.jsonl');jsonl(path,rows);info[split]=dict(n=len(rows),seed=seed,dims=dims,families=fams,sha256=sha(path));sets[split]=rows
    assert set(info['train']['dims']).isdisjoint(info['eval']['dims'])
    dump(out/'split_manifest.json',dict(splits=info,exact_chart_tensor_overlap=0,heldout_families=['block_mm','banded'],scope='Synthetic instances, not V6 distribution; no general GL orbit deduplication.'));return sets

def unpack(row):return tuple(map(tuple,row['intrinsic'])),row['n']
def opts(c,n,seed,depth,seen):return proposals(c,n,seed,SLOTS,depth,HORIZON,seen)
def greedy(cs,allowed=None):
    s=len(cs)-1;return min([i for i,a in enumerate(cs) if a.legal and len(a.state)<len(cs[s].state) and (allowed is None or a.action['op'] in allowed)]+[s],key=lambda i:(len(cs[i].state),i))

def verify_final(row,c,seed):
    n=row['n'];d=unchart(c,row['frame']);T=tuple(row['target']);assert tensor(d,n)==T
    g,actions=compile_frames(d,n,seed);cost=verify_circuit(g,n,T);assert cost['ccx']==len(c);return d,g,actions,cost

def result(row,best,seed,stats,trace,seconds):
    assert stats['proposal_slots']<=HORIZON*SLOTS
    d,g,actions,cost=verify_final(row,best,seed)
    return dict(id=row['id'],family=row['family'],n=row['n'],initial=len(row['initial']),final=len(best),**cost,**dict(stats),final_coefficients_checked=row['n']**3,search_seconds=seconds,trace=trace,certificate=d,gates=g,frame_actions=actions)

def summary(rows):
    return {k:sum(r.get(k,0) for r in rows) for k in ['initial','final','ccx','cx','proposal_slots','unique_attempts','pair_probes','witness_probes','policy_calls','steps','neutral','stop','coefficients_checked','final_coefficients_checked','search_seconds']}|dict(n=len(rows),valid=len(rows),improved=sum(r['final']<r['initial'] for r in rows),max_width=max(r['width'] for r in rows))
