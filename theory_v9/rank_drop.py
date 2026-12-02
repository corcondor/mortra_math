"""State-relative common rank-one extraction over GF(2).
Frozen intrinsic chart; exact shared rank-drop witnesses and safe STOP.
No learned-model performance is claimed by this deterministic search.
"""
from pathlib import Path
import sys, random, json, itertools, time, collections, argparse, hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'theory_v6'),str(ROOT/'theory_v3')]
from gauge import grouping,build,cert_pack,outer,factor,rank,xorall
from subspace import basis,span,optimize
from structure import inverse,mv,random_gl

def canon(c):return tuple(sorted(map(tuple,c)))
def chart(c,n):
    # Fixed ordered-certificate chart, extends span by coordinate vectors only if deficient.
    # Invariance is claimed only within factor spans, not arbitrary completion vectors.
    cols=[tuple(basis([t[k] for t in c]+[1<<i for i in range(n)])) for k in range(3)]
    inv=[inverse(x) for x in cols];assert all(x is not None for x in inv)
    return canon(tuple(mv(inv[k],t[k]) for k in range(3)) for t in c),cols

def unchart(c,cols):return canon(tuple(mv(cols[k],t[k]) for k in range(3)) for t in c)

def coords(B):return {x:i for i,x in enumerate(span(B))}
def descriptors(g,n):
    ans=[]
    for u,M in sorted(g.items()):
        f=factor(M,n);a,b=zip(*f)
        ans.append((u,M,coords(a),coords(b),len(f)))
    return ans

def pair_candidates(A,B,rng,cap):
    ca=sorted((A[2].keys()&B[2].keys())-{0});cb=sorted((A[3].keys()&B[3].keys())-{0})
    if not ca or not cb:return
    # For each a, solve two rank-drop equations in the shared row space by
    # enumeration of its basis coordinates (small dimensions). Cap search, not correctness.
    if len(ca)>cap:ca=rng.sample(ca,cap)
    if len(cb)>cap:cb=rng.sample(cb,cap)
    for a in ca:
        x,y=A[2][a],B[2][a]
        for b in cb:
            if (x&A[3][b]).bit_count()&1 and (y&B[3][b]).bit_count()&1:yield a,b

def apply_extraction(c,n,axis,a,b,us):
    g=grouping(c,axis,n);X=outer(a,b,n)
    if not (a and b and len(us)>=2 and len(set(us))==len(us) and all(u in g for u in us)):return None
    if not all(rank(g[u]^X,n)==rank(g[u],n)-1 for u in us):return None
    for u in us:g[u]^=X
    w=xorall(us)
    if w:g[w]=g.get(w,0)^X
    out=canon(build({u:M for u,M in g.items() if M},axis,n))
    assert cert_pack(out,n)==cert_pack(c,n)
    assert len(out)<=len(c)-len(us)+bool(w)
    return out

def actions(c,n,seed,cap=12,pair_cap=256):
    rng=random.Random(seed); proposals=[];stats=collections.Counter()
    for axis in range(3):
        g=grouping(c,axis,n);D=descriptors(g,n)
        base=sum(x[4] for x in D)
        if base<len(c):proposals.append((canon(build(g,axis,n)),{'op':'regroup','axis':axis}))
        pairs=list(itertools.combinations(D,2))
        # prioritise pair with overlapping high-rank spaces; random tie-break reproducible
        rng.shuffle(pairs);pairs.sort(key=lambda p:-min(p[0][4],p[1][4]))
        seen=set()
        for A,B in pairs[:pair_cap]:
            stats['pairs']+=1
            for a,b in pair_candidates(A,B,rng,cap):
                if (a,b) in seen:continue
                seen.add((a,b));stats['witnesses']+=1
                us=[u for u,M,ca,cb,r in D if a in ca and b in cb and ((ca[a]&cb[b]).bit_count()&1)]
                # Maximal set, plus zero-sum triples among its factors; subset of a maximal
                # set can improve merge opportunities. Cost computed exactly by build.
                subsets=[tuple(us)]
                if len(us)>2:
                    u_set=set(us)
                    subsets+=sorted({tuple(sorted((u,v,u^v))) for u,v in itertools.combinations(us,2) if u^v in u_set})
                for sub in subsets:
                    # Rank drop bound; verify only shortlisted exact cost via affected groups.
                    if len(sub)<2:continue
                    w=xorall(sub);X=outer(a,b,n);delta=-len(sub)
                    if w:
                        M=g.get(w,0)^(X if w in sub else 0)
                        delta+=rank(M^X,n)-rank(M,n)
                    cost=base+delta
                    if cost>=len(c):continue
                    proposals.append((cost,axis,a,b,sub))
        stats['unique_witnesses']+=len(seen)
    # materialize only the best few extraction actions, reduce repeated full-tensor checks
    direct=[p for p in proposals if len(p)==2];raw=[p for p in proposals if len(p)==5];raw.sort();stats['improving_witnesses']=len(raw)
    for cost,axis,a,b,sub in raw[:8]:
        out=apply_extraction(c,n,axis,a,b,sub);assert out is not None and len(out)==cost
        direct.append((out,dict(op='extract',axis=axis,a=a,b=b,us=sub)))
    return sorted(direct,key=lambda p:(len(p[0]),p[0])),stats

def run(c,n,seed,rounds=6,cap=12,pair_cap=256):
    target=cert_pack(c,n);c,frame=chart(c,n);trace=[];stats=collections.Counter();seen={c}
    for i in range(rounds):
        ds,s=actions(c,n,seed+i*1009,cap,pair_cap);stats.update(s)
        ds=[(d,a) for d,a in ds if len(d)<len(c) and d not in seen]
        if not ds:break
        d,a=ds[0];trace.append(dict(before=len(c),after=len(d),**a));c=d;seen.add(c)
    d=unchart(c,frame);assert cert_pack(d,n)==target
    return d,trace,dict(stats)

def independent(c,n):
    T=[[0]*n for _ in range(n)]
    for a,b,z in c:
        for i in range(n):
            if (a>>i)&1:
                for j in range(n):
                    if (b>>j)&1:T[i][j]^=z
    return T

def evaluate(path,output,limit=None):
    rows=[json.loads(x) for x in Path(path).read_text().splitlines()];rows=rows[:limit];out=[];st=time.monotonic()
    for i,t in enumerate(rows):
        n=t['n'];c=t['initial'];teacher=t['teacher_certificate'];target=independent(c,n)
        assert independent(teacher,n)==target
        d,trace,stats=run(c,n,60100+i,rounds=4,cap=8,pair_cap=256)
        e,tr2,s2=run(teacher,n,70100+i,rounds=4,cap=8,pair_cap=256)
        assert independent(d,n)==target==independent(e,n)
        best=min((d,e,canon(teacher)),key=len)
        # Test covariance of whole deterministic search under basis changes, with ordered input.
        rng=random.Random(7700+i);G=[random_gl(n,rng) for k in range(3)];cc=[tuple(mv(G[k],v) for k,v in enumerate(z)) for z in c]
        chart_a,_=chart(c,n);chart_b,_=chart(cc,n);assert chart_a==chart_b
        dd,_,_=run(cc,n,60100+i,rounds=4,cap=8,pair_cap=256)
        assert dd==canon(tuple(mv(G[k],v) for k,v in enumerate(z)) for z in d)
        out.append(dict(id=i,n=n,family=t['family'],initial=len(c),teacher=len(teacher),direct=len(d),post_teacher=len(e),portfolio=len(best),trace=trace,teacher_trace=tr2,stats=stats,teacher_stats=s2,certificate=best,initial_certificate=c,teacher_certificate=teacher))
        if (i+1)%12==0:print(i+1,[(k,sum(r[k] for r in out)) for k in ['initial','teacher','direct','post_teacher','portfolio']],flush=True)
    g={}
    for r in out:
        x=g.setdefault(r['family'],collections.Counter());x.update({k:r[k] for k in ['initial','teacher','direct','post_teacher','portfolio']});x['n']+=1;x['beats_teacher']+=r['portfolio']<r['teacher']
    summary=dict(n=len(out),totals={k:sum(r[k] for r in out) for k in ['initial','teacher','direct','post_teacher','portfolio']},beats_teacher=sum(r['portfolio']<r['teacher'] for r in out),direct_beats_teacher=sum(r['direct']<r['teacher'] for r in out),direct_matches_teacher=sum(r['direct']==r['teacher'] for r in out),basis_covariance_pass=len(out),coefficient_comparisons=4*sum(r['n']**3 for r in out),groups={k:dict(v) for k,v in g.items()},seconds=time.monotonic()-st,source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),counts=dict(sum((collections.Counter(r['stats'])+collections.Counter(r['teacher_stats']) for r in out),collections.Counter())))
    Path(output).write_text(json.dumps(dict(summary=summary,rows=out),separators=(',',':')));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path');p.add_argument('output');p.add_argument('--limit',type=int);a=p.parse_args();evaluate(**vars(a))
