import glob,json,random,time
from benchmark import verify_independent,disguise,quotient
from structure import *
from centroid import legacy
from tower import improve

def check(T,b,seed,f,n):
    T=tuple(map(tuple,T));b=list(map(tuple,b));assert verify_independent(T,b)
    c,info=improve(T,seed,b);assert verify_independent(T,c)
    return dict(family=f,n=n,seed=seed,before=len(b),after=len(c),tower=info,tensor=T,certificate=c)

def main():
    old=[r for f in sorted(glob.glob('result_*.json')) for r in json.load(open(f))];out=[];t=time.monotonic()
    for r in old:
        T=tuple(map(tuple,r['tensor']));b=min((r['legacy_certificate'],r['centroid_certificate']),key=len)
        if r['optimal']:
            assert verify_independent(T,b);row=dict(family=r['family'],n=r['n'],seed=r['seed'],before=len(b),after=len(b),tower=None,tensor=T,certificate=b)
        else:row=check(T,b,r['seed'],r['family'],r['n'])
        row['split']='v3';out.append(row)
    print('V3 replay:',len(out),sum(r['before'] for r in out),sum(r['after'] for r in out),flush=True)
    for n in (6,8,9,10,12,15,16):
        for seed in (20261251,20261252,20261253):
            rng=random.Random(seed+n*100);p=irreducible(n,rng);T=disguise(quotient(p),rng);b,_=legacy(T,seed,128)
            row=check(T,b,seed,'field_holdout',n);row['split']='holdout';out.append(row)
        q=out[-3:];print('holdout',n,sum(r['before'] for r in q),sum(r['after'] for r in q),flush=True)
    sums={}
    for r in out:
        k=r['split']+':'+r['family'];s=sums.setdefault(k,dict(n=0,before=0,after=0,improved=0,coefficients=0));s['n']+=1;s['before']+=r['before'];s['after']+=r['after'];s['improved']+=r['after']<r['before'];s['coefficients']+=r['n']**3
    with open('tower_results.json','w') as f:json.dump(out,f,separators=(',',':'))
    with open('tower_summary.json','w') as f:json.dump(dict(groups=sums,seconds=time.monotonic()-t),f,indent=2)
    print(json.dumps(sums),flush=True)
if __name__=='__main__':main()
