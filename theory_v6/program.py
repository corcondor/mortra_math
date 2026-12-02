"""Executable multi-step subspace programs for post-training.
The policy outputs new basis masks, not indices in an enumerated macro list.
Every intermediate certificate is independently checked over all coefficients.
"""
import argparse, json, pathlib, random, sys, time
from gauge import ROOT,pack,cert_pack,grouping,build,rank,outer
from subspace import basis,recompose,optimize
sys.path.insert(0,str(ROOT/'theory_v3'))
from structure import tensor,irreducible,matroid_baseline

MAX_STEPS=4; MAX_DIM=4; EXCURSION=2

def parse(text):
    if isinstance(text,list):text=''.join(str(x.get('content','')) if isinstance(x,dict) else str(x) for x in text)
    if not isinstance(text,str):return None
    if '<|channel|>final<|message|>' in text:text=text.rsplit('<|channel|>final<|message|>',1)[-1]
    decoder=json.JSONDecoder()
    for i in reversed([i for i,c in enumerate(text) if c=='{']):
        try:
            p,_=decoder.raw_decode(text[i:])
            if isinstance(p,dict) and set(p)=={'steps'}:return p['steps']
        except ValueError:pass
    return None

def execute(n,initial,steps):
    if not isinstance(steps,list) or len(steps)>MAX_STEPS:return None
    c=list(map(tuple,initial));target=cert_pack(c,n);upper=len(c)+EXCURSION;trace=[]
    for step in steps:
        if not isinstance(step,list) or not 2<=len(step)<=MAX_DIM+1 or any(type(x) is not int for x in step):return None
        axis,*B=step
        if not 0<=axis<3 or any(not 0<x<1<<n for x in B) or len(basis(B))!=len(B):return None
        g=grouping(c,axis,n);out,members,_=recompose(g,B,n)
        h={k:m for k,m in g.items() if k not in members};h.update(out);d=build(h,axis,n)
        if len(d)>upper:return None
        assert cert_pack(d,n)==target
        trace.append(len(d));c=d
    return c,trace

def lower(n,cert):
    # Every rank-one tensor contributes at most one to each mode flattening rank.
    ranks=[]
    for k in range(3):
        g=grouping(cert,k,n)
        slices=[0]*n
        for u,m in g.items():
            for j in range(n):
                if u>>j&1:slices[j]^=m
        ranks.append(len(basis(slices)))
    return max(ranks)

def reward(n,initial,completion):
    p=parse(completion);out=execute(n,initial,p)
    if out is None:return -1.0
    c,_=out;u=len(initial);l=lower(n,initial)
    return 0.25+0.75*max(-1.,min(1.,(u-len(c))/max(1,u-l)))

def case(n,f,rng,seed,samples):
    if f=='random':T=tuple(tuple(rng.randrange(1<<n) for _ in range(n)) for _ in range(n))
    elif f=='latent_rank':
        terms=[tuple(rng.randrange(1,1<<n) for _ in range(3)) for _ in range(2*n+1)]
        p=cert_pack(terms,n);T=tuple(tuple((p>>(n*(i*n+j)))&((1<<n)-1) for j in range(n)) for i in range(n))
    else:
        p=irreducible(n,rng) if f=='field' else (1<<n)|(1 if f=='cyclic' else 0)
        T=tensor(p,rng)
    raw=[(1<<i,1<<j,z) for i,row in enumerate(T) for j,z in enumerate(row) if z]
    initial=build(grouping(raw,0,n),0,n)
    # Stronger baseline in full space, before the search starts.
    matroid=matroid_baseline(T,random.Random(seed),cap=256)
    assert pack(T,n)==cert_pack(initial,n)==cert_pack(matroid,n)
    if len(matroid)<len(initial):initial=matroid
    # Allow exact, independently certified search from the chosen initial point.
    teacher,info=optimize(initial,n,seed,rounds=MAX_STEPS,samples=samples,maxdim=MAX_DIM)
    # Empty basis moves represent same-axis rank regrouping; express as one-dimensional
    # basis selected from an existing group. execute() normalizes the whole axis.
    steps=[];cur=initial
    for a in info['trajectory']:
        B=a['basis'] or [next(iter(grouping(cur,a['axis'],n)))]
        step=[a['axis'],*B];x=execute(n,cur,[step]);assert x is not None and len(x[0])==a['after'];cur=x[0];steps.append(step)
    replay=execute(n,initial,steps);assert replay is not None and len(replay[0])==len(teacher) and pack(T,n)==cert_pack(teacher,n)
    compact=json.dumps({'n':n,'terms':initial},separators=(',',':'))
    prompt=('Optimize this exact GF(2) bilinear tensor decomposition. A term [a,b,c] uses nonzero bit masks. '
        'Output JSON {"steps":[[axis,u,v,...],...]} with at most 4 steps. Axis 0,1,2; each step has 1 to 4 independent nonzero masks spanning a chosen subspace. '
        'All current factor groups in that span are recomposed using a minimum-rank-weight dual basis; every group in that axis is rank-factorized. '
        'The span need not be in any pre-enumerated list. Intermediate cost <= initial+2. Minimize final number of terms. Empty steps is legal. Input: '+compact)
    return dict(n=n,family=f,seed=seed,initial=initial,lower=lower(n,initial),initial_cost=len(initial),teacher_cost=len(teacher),teacher_steps=steps,teacher_certificate=teacher,search_subspaces=info['subspaces'],messages=[{'role':'user','content':prompt},{'role':'assistant','content':json.dumps({'steps':steps},separators=(',',':'))}])

def generate(count,dims,seed,samples,filename):
    rng=random.Random(seed);rows=[];start=time.monotonic()
    families=['random','latent_rank','field','cyclic','truncated']
    for i in range(count):
        n=dims[i%len(dims)];f=families[(i//len(dims))%len(families)];s=rng.randrange(1<<32)
        r=case(n,f,rng,s,samples);rows.append(r)
    with open(filename,'w') as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
    return rows,dict(n=len(rows),initial=sum(r['initial_cost'] for r in rows),teacher=sum(r['teacher_cost'] for r in rows),improved=sum(r['teacher_cost']<r['initial_cost'] for r in rows),multi_step=sum(len(r['teacher_steps'])>1 for r in rows),subspaces=sum(r['search_subspaces'] for r in rows),seconds=time.monotonic()-start)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=1000);p.add_argument('--test',type=int,default=100);p.add_argument('--samples',type=int,default=32);p.add_argument('--out',default='program_data');a=p.parse_args();d=pathlib.Path(a.out);d.mkdir(parents=True,exist_ok=True)
    train,x=generate(a.train,[4,5,6,7],20261274,a.samples,d/'train.jsonl');test,y=generate(a.test,[8,9,10],20261275,a.samples*4,d/'test.jsonl');assert not {r['n'] for r in train}&{r['n'] for r in test}
    summary={'train':x,'test':y};(d/'manifest.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
