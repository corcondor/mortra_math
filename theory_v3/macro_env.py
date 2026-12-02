"""Exact multi-coordinate macro selection. Every candidate is verified.
No random basis masks need to be guessed by the language model.
"""
import random, json, argparse, time
from pathlib import Path
from structure import *
MODES=('karatsuba','crt','adaptive','adaptive_crt')
FAMILIES=('field','truncated','cyclic','mixed','random','random_quotient')
def problem(n,f,r):
    if f=='random':return tuple(tuple(r.randrange(1<<n) for _ in range(n)) for _ in range(n))
    if f=='field':p=irreducible(n,r)
    elif f=='truncated':p=1<<n
    elif f=='cyclic':p=(1<<n)|1
    elif f=='mixed':
        d=max(1,n//2-1);p=pmul(irreducible(d,r),irreducible(n-d,r))
    else:p=(1<<n)|r.randrange(1<<n)
    return tensor(p,r)
def make_case(T, seed, views=3):
    n=len(T);r=random.Random(seed)
    base=matroid_baseline(T,random.Random(seed),cap=128)
    recs=[];seen=set()
    for i in range(views*2):
        rec=recognize(T,r,tries=48)
        if rec and rec[0] not in seen:
            recs.append(rec);seen.add(rec[0])
        if len(recs)>=views:break
        if rec is None:break
    desc=[];costs={'basis':len(base)};certs={'basis':base}
    for j,rec in enumerate(recs):
        p=rec[0];blocks=factor_blocks(p)
        desc.append(dict(view=j,modulus=p,primary_degrees=sorted(q.bit_length()-1 for q in blocks),weight=p.bit_count()))
        for m in MODES:
            c=transport(rec,(crt_cert if 'crt' in m else quotient_cert)(p,2 if 'adaptive' in m else 0))
            assert verify(T,c)
            key=f'{j}:{m}';costs[key]=len(c);certs[key]=c
    assert verify(T,base)
    target=min(costs,key=lambda k:(costs[k],k!='basis',k))
    fixed='0:adaptive_crt' if recs else 'basis'
    prompt=('Select one exact algebraic multiplication macro over GF(2). A deterministic tool recovered the following equivalent quotient coordinates. Each listed view supports karatsuba, crt, adaptive, adaptive_crt. Choose a single action minimizing nonlinear products. The action basis uses the certified matrix-slice algorithm. Return JSON only, e.g. {"action":"0:adaptive_crt"} or {"action":"basis"}. '+json.dumps({'dimension':n,'views':desc},separators=(',',':')))
    return dict(messages=[{'role':'user','content':prompt},{'role':'assistant','content':json.dumps({'action':target},separators=(',',':'))}],tensor=T,seed=seed,costs=costs,teacher=target,fixed=fixed,n=n),certs

def generate(path,count,dims,seed):
    rng=random.Random(seed);summary={'n':count,'basis':0,'fixed':0,'oracle':0,'strict_oracle_gain':0,'certificates_verified':0};start=time.monotonic()
    with open(path,'w') as f:
        for i in range(count):
            family=FAMILIES[i%len(FAMILIES)];n=rng.choice(dims);T=problem(n,family,rng)
            row,certs=make_case(T,rng.randrange(1<<31));row['family']=family;cost=row['costs'];best=cost[row['teacher']];fixed=cost[row['fixed']]
            summary['basis']+=cost['basis'];summary['fixed']+=fixed;summary['oracle']+=best;summary['strict_oracle_gain']+=best<fixed;summary['certificates_verified']+=len(certs)
            f.write(json.dumps(row,separators=(',',':'))+'\n')
            if (i+1)%100==0:print(path,i+1,flush=True)
    summary['seconds']=time.monotonic()-start;print(summary,flush=True);return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=3000);p.add_argument('--test',type=int,default=96);p.add_argument('--out',default='data');a=p.parse_args();d=Path(a.out);d.mkdir(exist_ok=True,parents=True)
    s={'train':generate(d/'train.jsonl',a.train,[4,5,6,7,9,10,11],20261221),'test':generate(d/'test.jsonl',a.test,[8,12,16],20261222)};(d/'manifest.json').write_text(json.dumps(s,indent=2))
