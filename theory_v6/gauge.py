"""Certified multi-term gauge search over GF(2); square tensors, n<=16.
For a zero-sum collection of distinct factors u_i, shift each matrix M_i
by the same X: sum u_i tensor X = 0. Each matrix is refactored at exact rank.
This searches a bounded portfolio of shifts, not globally minimum tensor rank.
"""
import argparse, collections, itertools, json, pathlib, random, time
ROOT=pathlib.Path(__file__).resolve().parent.parent

def xorall(xs):
    v=0
    for x in xs: v^=x
    return v

def outer(a,b,n):
    m=0
    while a:
        bit=a&-a; m^=b<<(n*(bit.bit_length()-1)); a^=bit
    return m

def factor(M,n):
    piv={};basis=[];left=[];mask=(1<<n)-1
    for i in range(n):
        v=(M>>(i*n))&mask; c=0
        while v:
            k=v.bit_length()-1
            if k in piv:
                w,j=piv[k];v^=w;c^=1<<j
            else:
                j=len(basis);basis.append(v);left.append(0);piv[k]=(v,j);c^=1<<j;break
        while c:
            bit=c&-c;left[bit.bit_length()-1]|=1<<i;c^=bit
    return list(zip(left,basis))

def rank(M,n):
    piv={};mask=(1<<n)-1
    for i in range(n):
        v=(M>>(i*n))&mask
        while v:
            k=v.bit_length()-1
            if k in piv:v^=piv[k]
            else:piv[k]=v;break
    return len(piv)

def pack(T,n):return xorall(z<<(n*(i*n+j)) for i,row in enumerate(T) for j,z in enumerate(row))
def cert_pack(cert,n):
    assert all(len(t)==3 and all(type(v) is int and 0<v<1<<n for v in t) for t in cert)
    return xorall(outer(a,outer(b,c,n),n*n) for a,b,c in cert)

def grouping(cert,axis,n):
    g=collections.defaultdict(int)
    for t in cert:g[t[axis]]^=outer(t[(axis+1)%3],t[(axis+2)%3],n)
    return {a:m for a,m in g.items() if m}

def build(g,axis,n):
    c=[]
    for a,m in sorted(g.items()):
        for b,d in factor(m,n):
            t=[0]*3;t[axis]=a;t[(axis+1)%3]=b;t[(axis+2)%3]=d;c.append(tuple(t))
    return c

def relations(keys,rng,cap):
    k=set(keys);pairs=collections.defaultdict(list);tri=set();quad=set()
    for a,b in itertools.combinations(sorted(keys),2):
        c=a^b
        if c in k:tri.add(tuple(sorted((a,b,c))))
        pairs[c].append((a,b))
    for v in pairs.values():
        for p,q in itertools.combinations(v,2):
            s=tuple(sorted(p+q))
            if len(set(s))==4:quad.add(s)
    quad=sorted(quad)
    if len(quad)>cap:quad=rng.sample(quad,cap)
    return sorted(tri)+quad

def optimize(cert,n,seed,rounds=4,cap=128,shifts=12):
    rng=random.Random(seed);c=list(map(tuple,cert));log=[];checked=0;rel_count=0
    for step in range(rounds):
        best=c;action=None
        for axis in range(3):
            g=grouping(c,axis,n);f={a:factor(m,n) for a,m in g.items()};r={a:len(v) for a,v in f.items()};base=sum(r.values())
            if base<len(best):best=build(g,axis,n);action={'axis':axis,'relation':[],'shift':0}
            for rel in relations(g,rng,cap):
                rel_count+=1;assert xorall(rel)==0
                old=sum(r[a] for a in rel);ms=[g[a] for a in rel]
                aa=sorted({a for u in rel for a,b in f[u]});bb=sorted({b for u in rel for a,b in f[u]})
                xs=set(ms)|{a^b for a,b in itertools.combinations(ms,2)}
                prod=len(aa)*len(bb)
                if prod<=shifts:xs.update(outer(a,b,n) for a in aa for b in bb)
                else:xs.update(outer(rng.choice(aa),rng.choice(bb),n) for _ in range(shifts))
                for x in sorted(xs-{0}):
                    checked+=1;v=base-old
                    for a in rel:
                        v+=rank(g[a]^x,n)
                        if v>=len(best):break
                    if v<len(best):
                        h=dict(g)
                        for a in rel:h[a]^=x
                        cand=build(h,axis,n);assert len(cand)==v
                        best=cand;action={'axis':axis,'relation':list(rel),'shift':hex(x)}
        if len(best)>=len(c):break
        log.append(dict(before=len(c),after=len(best),**action));c=best
    return c,dict(relations=rel_count,shifts=checked,trajectory=log)

def replay(rounds,cap,shifts):
    t=time.monotonic();tower=json.loads((ROOT/'theory_v4/tower_results.json').read_text());flip=json.loads((ROOT/'theory_v5/flip_results.json').read_text());bridge=json.loads((ROOT/'theory_v5/bridge_results.json').read_text());rows=[]
    assert len(tower)==len(flip)==len(bridge)
    for i,(x,f,b) in enumerate(zip(tower,flip,bridge)):
        assert f['id']==b['id']==i and x['n']==f['n']==b['n'] and x['family']==f['family']==b['family']
        n=x['n'];c=min([x['certificate']]+[z['certificate'] for z in f['runs']+b['runs']],key=len);target=pack(x['tensor'],n);assert target==cert_pack(c,n)
        out,s=optimize(c,n,20261270+10007*i,rounds,cap,shifts);assert len(out)<=len(c) and target==cert_pack(out,n),(i,x['family'])
        rows.append(dict(id=i,n=n,family=x['family'],before=len(c),after=len(out),certificate=out,**s))
    g={}
    for r in rows:
        a=g.setdefault(r['family'],dict(n=0,before=0,after=0,improved=0));a['n']+=1;a['before']+=r['before'];a['after']+=r['after'];a['improved']+=r['after']<r['before']
    summary=dict(config=dict(rounds=rounds,cap=cap,shifts=shifts),n=len(rows),before=sum(r['before'] for r in rows),after=sum(r['after'] for r in rows),improved=sum(r['after']<r['before'] for r in rows),relations=sum(r['relations'] for r in rows),shifts=sum(r['shifts'] for r in rows),certificates_verified=2*len(rows),coefficients_verified=2*sum(r['n']**3 for r in rows),groups=g,seconds=time.monotonic()-t)
    out=ROOT/'theory_v6';(out/'gauge_summary.json').write_text(json.dumps(summary,indent=2));(out/'gauge_results.json').write_text(json.dumps(rows,separators=(',',':')));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=int,default=4);p.add_argument('--cap',type=int,default=128);p.add_argument('--shifts',type=int,default=12);replay(**vars(p.parse_args()))
