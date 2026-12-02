"""Certified multi-step algebraic programs over GF(2), CPU-only evaluator.
A plan selects one recovered coordinate, CRT use, and a reusable recursion schedule.
"""
import json, random, re, time, argparse, itertools
from collections import Counter
from pathlib import Path
from structure import (clean, naive_poly, trans, rem, pmul, pdiv, factor_blocks,
                       recognize, transport, verify, matroid_baseline, quotient_cert, crt_cert)
from macro_env import problem
from eval_crt import auxiliary_cert, auxiliary_from_blocks, blocks, pool, degree

FAMILIES=('field','truncated','cyclic','mixed','random_quotient','random')

def poly(a,b,w,splits):
    n=len(a)
    direct=naive_poly(a,b,w)
    if n<=1: return direct
    k=splits.get(n,(n+1)//2)
    if not 1<=k<n: raise ValueError('illegal split')
    # Keep low half >= high half, avoiding asymmetric padding errors.
    if 2*k<n: raise ValueError('split too small')
    m=n-k
    def W(i): return w[i] if i<len(w) else 0
    aa,ab=a[:k],a[k:]; ba,bb=b[:k],b[k:]
    ac=[aa[i]^(ab[i] if i<m else 0) for i in range(k)]
    bc=[ba[i]^(bb[i] if i<m else 0) for i in range(k)]
    alt=clean(poly(aa,ba,[W(i)^W(i+k) for i in range(2*k-1)],splits)
             +poly(ab,bb,[W(i+k)^W(i+2*k) for i in range(2*m-1)],splits)
             +poly(ac,bc,[W(i+k) for i in range(2*k-1)],splits))
    return min((direct,alt),key=len)

def local_cert(p,use_crt,splits):
    n=p.bit_length()-1; blocks=factor_blocks(p) if use_crt else [p]
    if len(blocks)==1:
        a=[1<<i for i in range(n)]
        return poly(a,a,[rem(1<<i,p) for i in range(2*n-1)],splits)
    terms=[]
    for q in blocks:
        d=q.bit_length()-1; h,r=pdiv(p,q);assert not r
        t=next(t for t in range(1,1<<d) if rem(pmul(h,t),q)==1)
        E=rem(pmul(h,t),p); coords=tuple(rem(1<<j,q) for j in range(n))
        a=[trans(coords,1<<i) for i in range(d)]
        terms+=poly(a,a,[rem(pmul(E,1<<i),p) for i in range(2*d-1)],splits)
    return clean(terms)

def plan_key(p):return json.dumps(p,sort_keys=True,separators=(',',':'))
def make_plan(v,crt,splits=None):return {'view':v,'crt':int(crt),'splits':sorted([[int(n),int(k)] for n,k in (splits or {}).items()])}
def parse_plan(text,n,views):
    # Strict schema, no code execution; accept a JSON object even after harmony channels.
    for m in reversed(list(re.finditer(r'\{[^{}]*\}',text))):
        try:
            p=json.loads(m.group())
            if set(p)=={'view'} and type(p['view']) is int and p['view'] in (-1,-2):return p
            if set(p)=={'view','nodes'}:
                v,ns=p['view'],p['nodes']
                if type(v) is not int or not 0<=v<views or not isinstance(ns,list) or not ns or len(ns)>2*n+4 or any(type(q) is not int or not 2<=q<128 for q in ns):continue
                if not 2*n-1<=sum(degree(q) for q in ns)<=2*n+4:continue
                prod=1
                for q in ns:
                    from eval_crt import pinv
                    pinv(prod,q);prod=pmul(prod,q)
                return {'view':v,'nodes':sorted(ns)}
            if set(p)=={'view','aux'} and type(p['view']) is int and 0<=p['view']<views and type(p['aux']) is int and 0<=p['aux']<6:return p
            if set(p)!={'view','crt','splits'}:continue
            v,c,s=p['view'],p['crt'],p['splits']
            if type(v) is not int or not 0<=v<views or type(c) is not int or c not in (0,1) or not isinstance(s,list) or len(s)>n:continue
            d={}
            for a in s:
                if not isinstance(a,list) or len(a)!=2 or any(type(x) is not int for x in a):raise ValueError
                i,k=a
                if not 2<=i<=n or not (i+1)//2<=k<i or i in d:raise ValueError
                d[i]=k
            return make_plan(v,c,d)
        except (ValueError,TypeError,KeyError):continue
    return None

def random_plan(n,views,rng):
    if views==0:return {'view':-1}
    if rng.random()<.5:
        v=rng.randrange(views);ns=list(blocks(n,rng.randrange(6)))
        j=rng.randrange(len(ns));opts=[q for q in pool() if degree(q)==degree(ns[j]) and q not in ns]
        rng.shuffle(opts)
        for q in opts:
            trial={'view':v,'nodes':sorted(ns[:j]+[q]+ns[j+1:])}
            if parse_plan(plan_key(trial),n,views) is not None:return trial
        return {'view':v,'aux':rng.randrange(6)}
    return make_plan(rng.randrange(views),rng.randrange(2),{i:rng.randrange((i+1)//2,i) for i in range(3,n+1) if rng.random()<.5})

def build_case(n,f,seed,views=3,teacher_trials=16):
    r=random.Random(seed);T=problem(n,f,r);base=matroid_baseline(T,random.Random(seed),cap=128)
    recs=[];seen=set()
    for i in range(views*3):
        rec=recognize(T,r,tries=48)
        if rec is None:break
        if rec[0] not in seen:recs.append(rec);seen.add(rec[0])
        if len(recs)==views:break
    desc=[{'view':i,'modulus':rec[0],'primary_degrees':sorted(q.bit_length()-1 for q in factor_blocks(rec[0]))} for i,rec in enumerate(recs)]
    macros=[base]
    for rec in recs:
        for crt in (False,True):
            for adaptive in (0,2):
                c=transport(rec,(crt_cert if crt else quotient_cert)(rec[0],adaptive));assert verify(T,c);macros.append(c)
    strongest=min(macros,key=len)
    fixed={'view':0,'crt':1,'splits':[]} if recs else {'view':-1}
    row=dict(n=n,family=f,seed=seed,tensor=T,recs=recs,base_cert=base,macro_cost=len(strongest),macro_cert=strongest,fixed=fixed)
    fixed_c=evaluate_plan(row,fixed);assert fixed_c is not None
    row['fixed_cost']=len(fixed_c)
    row['aux_fixed_cost']=len(evaluate_plan(row,{'view':0,'aux':0})) if recs else len(base)
    row['strong_cost']=min(row['macro_cost'],row['aux_fixed_cost'])
    candidates=[{'view':-2},{'view':-1},fixed]+[make_plan(i,c) for i in range(len(recs)) for c in (0,1)]
    candidates += [{'view':i,'aux':0} for i in range(len(recs))]
    candidates += [random_plan(n,len(recs),r) for _ in range(teacher_trials)]
    best=None;best_plan=None
    for plan in candidates:
        c=evaluate_plan(row,plan); assert c is not None
        if best is None or len(c)<len(best):best=c;best_plan=plan
    row.update(teacher=best_plan,teacher_cost=len(best))
    row['prompt']='Construct an exact GF(2) multiplication program. Choose a recovered coordinate view, CRT decomposition (0/1), and a reusable split schedule: for each [size,k], ceil(size/2)<=k<size; unspecified sizes use balanced split. Minimize nonlinear products. An alternative is auxiliary CRT interpolation (reconstruct the full polynomial product using low-degree coprime evaluation moduli, then reduce), with policy 0..5: {"view":0,"aux":0}. Or synthesize your own evaluation-node moduli (binary polynomial bit masks, degree 1..6, pairwise coprime, total degree 2n-1..2n+4): {"view":0,"nodes":[2,3,7,11]}. Output JSON only, e.g. {"view":0,"crt":1,"splits":[[5,3],[8,5]]}; {"view":-1} selects the matrix-slice baseline; {"view":-2} selects the best verified legacy macro portfolio. ' + json.dumps({'dimension':n,'views':desc},separators=(',',':'))
    return row

def evaluate_plan(row,plan):
    if plan is None:return None
    n=row['n'];T=tuple(tuple(t) for t in row['tensor']); recs=row['recs']
    p=parse_plan(plan_key(plan),n,len(recs))
    if p is None:return None
    if p['view'] in (-1,-2):cert=[tuple(x) for x in row['base_cert' if p['view']==-1 else 'macro_cert']]
    else:
        rec=recs[p['view']]
        if 'nodes' in p: cert=transport(rec,auxiliary_from_blocks(rec[0],tuple(p['nodes'])))
        elif 'aux' in p: cert=transport(rec,auxiliary_cert(rec[0],p['aux']))
        else: cert=transport(rec,local_cert(rec[0],p['crt'],dict(p['splits'])))
    if not verify(T,cert):raise AssertionError('coefficient mismatch')
    return cert

def reward(row,plan):
    c=evaluate_plan(row,plan)
    if c is None:return -1.0
    # Strong macro portfolio rather than a deliberately weak baseline.
    return 1.0+(row['strong_cost']-len(c))/max(1,row['strong_cost'])

def generate(path,count,dims,seed,teacher_trials=16):
    rng=random.Random(seed);rows=[];t=time.monotonic()
    for i in range(count):
        row=build_case(rng.choice(dims),FAMILIES[i%len(FAMILIES)],rng.randrange(1<<63),teacher_trials=teacher_trials);rows.append(row)
        if (i+1)%100==0:print('generated',i+1,'/',count,flush=True)
    Path(path).write_text('\n'.join(json.dumps(x,separators=(',',':')) for x in rows)+'\n')
    stats={'count':count,'seed':seed,'dims':dims,'macro_cost':sum(x['macro_cost'] for x in rows),'teacher_cost':sum(x['teacher_cost'] for x in rows),'fixed_cost':sum(x['fixed_cost'] for x in rows),'strong_cost':sum(x['strong_cost'] for x in rows),'teacher_better_strong':sum(x['teacher_cost']<x['strong_cost'] for x in rows),'teacher_better_macro':sum(x['teacher_cost']<x['macro_cost'] for x in rows),'teacher_worse_macro':sum(x['teacher_cost']>x['macro_cost'] for x in rows),'seconds':time.monotonic()-t}
    print(stats,flush=True);return rows,stats

def cpu_test(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows,stats=generate(out/'smoke.jsonl',48,[8,12,16],20261233,24)
    checks=0
    for i,row in enumerate(rows):
        r=random.Random(i+113)
        assert evaluate_plan(row,row['teacher']) is not None
        for _ in range(8):
            assert evaluate_plan(row,random_plan(row['n'],len(row['recs']),r)) is not None;checks+=1
        assert parse_plan('{"view":0,"crt":1,"splits":[[5,0]]}',row['n'],len(row['recs'])) is None
    stats.update(random_plan_checks=checks,teacher_checks=len(rows),coefficient_mismatches=0)
    (out/'summary.json').write_text(json.dumps(stats,indent=2));print(stats,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',default='smoke_plan');a=p.parse_args();cpu_test(a.smoke)
