"""Replay V6 logs and test a state-relative factor-index action representation.
Run: python theory_v8/intrinsic_audit.py /path/to/v6_run
Input test.jsonl must be exactly the saved V6 test, not used for training.
"""
import collections, hashlib, json, pathlib, sys, time
ROOT=pathlib.Path(__file__).resolve().parents[1]
if (ROOT/'theory_v6').is_dir():sys.path.insert(0,str(ROOT/'theory_v6'))
from program import execute,parse
from gauge import grouping,build,cert_pack
from subspace import basis,span

def independent(c,n):
    out=[[0]*n for _ in range(n)]
    for a,b,z in c:
        for i in range(n):
            if a>>i&1:
                for j in range(n):
                    if b>>j&1:out[i][j]^=z
    return out

def factors(c,axis,n):
    # First occurrence order is invariant under invertible basis changes of the ordered certificate.
    g=grouping(c,axis,n)
    return list(dict.fromkeys(t[axis] for t in c if t[axis] in g))

def decode(c,n,action):
    axis,*ids=action
    if axis not in range(3) or not 1<=len(ids)<=4 or len(set(ids))!=len(ids):return None
    fs=factors(c,axis,n)
    if any(type(i) is not int or not 0<=i<len(fs) for i in ids):return None
    B=[fs[i] for i in ids]
    if len(basis(B))!=len(B):return None
    # Reproduce original teacher's canonical mask-basis order.
    return [axis,*basis(sorted(span(B)[1:]))]

def encode(c,n,step):
    axis,*B=step;W=set(span(B)[1:]);fs=factors(c,axis,n)
    ids=[];selected=[]
    for i,x in enumerate(fs):
        if x in W and len(basis(selected+[x]))>len(selected):ids.append(i);selected.append(x)
        if len(selected)==len(B):break
    if len(selected)!=len(B):return None
    assert set(span(selected))==set(span(B))
    return [axis,*ids]

def main():
    p=pathlib.Path(sys.argv[1]);tf=p/'test.jsonl'
    if not tf.exists():tf=p/'test.jsonl.bin'
    digest=hashlib.sha256(tf.read_bytes()).hexdigest()
    assert digest==json.loads((p/'data_hashes.json').read_text())['test.jsonl']
    ts=[json.loads(x) for x in tf.read_text().splitlines()]
    s=time.monotonic(); result={'n':len(ts),'test_sha256':digest,'scope':'Retrospective audit on the already evaluated test set; not a new model run.'}
    totals=collections.Counter(); targets=[]
    for t in ts:
        n=t['n']; initial=t['initial']; target=independent(initial,n);targets.append(target)
        assert independent(t['teacher_certificate'],n)==target
        z=execute(n,initial,t['teacher_steps']);assert z is not None and len(z[0])==t['teacher_cost'] and independent(z[0],n)==target
        c=initial;complete=True;enc=[];trace=[]
        for step in t['teacher_steps']:
            totals['teacher_steps']+=1
            a=encode(c,n,step)
            if a is None:complete=False;break
            d=decode(c,n,a);assert d is not None
            z=execute(n,c,[d]);assert z is not None and independent(z[0],n)==target
            c=z[0];enc.append(a);trace.append(len(c));totals['encoded_teacher_steps']+=1
        totals['complete_intrinsic_teacher']+=complete
        totals['same_teacher_cost']+=complete and len(c)==t['teacher_cost']
    result['intrinsic']=dict(totals)
    result['stages']={}
    for label in ('sft','grpo'):
        rows=json.loads((p/f'v6_{label}_after.json').read_text())['rows'];assert len(rows)==len(ts)
        stats=collections.Counter(); masks=collections.Counter();families=collections.defaultdict(collections.Counter)
        for t,r,target in zip(ts,rows,targets):
            n=t['n'];init=t['initial'];u=len(init);assert r['n']==n and r['family']==t['family'] and r['initial']==u and r['teacher']==t['teacher_cost']
            steps=parse(r['completion']);assert steps==r['steps'];z=execute(n,init,steps);assert (z is not None)==r['valid']
            cost=u
            if z is not None:
                c,trace=z;assert len(c)==r['raw_cost'] and independent(c,n)==target and independent(r['certificate'],n)==target
                stats['valid']+=1;cost=min(u,len(c));seen=set();prev=u
                for st,after in zip(steps,trace):
                    key=(st[0],tuple(sorted(span(st[1:]))));stats['operations']+=1;stats['repeated_span_steps']+=key in seen;seen.add(key);stats['cost_unchanged_steps']+=after==prev;prev=after
                stats['repeated_span_cases']+=len(seen)<len(steps)
            assert cost==r['deployed_cost'];pref=u;axis_c=init
            if isinstance(steps,list):
                for st in steps:
                    if isinstance(st,list) and all(type(x) is int for x in st):masks.update(st[1:])
                for j in range(1,min(4,len(steps))+1):
                    zz=execute(n,init,steps[:j]);
                    if zz is None:break
                    assert independent(zz[0],n)==target;pref=min(pref,len(zz[0]))
                for st in steps[:4]:
                    if not isinstance(st,list) or not st or type(st[0]) is not int or not 0<=st[0]<3:break
                    axis_c=build(grouping(axis_c,st[0],n),st[0],n)
            assert independent(axis_c,n)==target
            c=init;trials=0
            for _ in range(4):
                ds=[build(grouping(c,a,n),a,n) for a in range(3)];trials+=3;d=min(ds,key=len)
                if len(d)>=len(c):break
                c=d
            assert independent(c,n)==target
            vals=dict(initial=u,deployed=cost,teacher=t['teacher_cost'],prefix_safe=pref,greedy_axis=len(c),model_axis_only=len(axis_c),axis_trials=trials)
            stats.update(vals);families[t['family']].update(vals)
            stats['greedy_beats_model']+=len(c)<cost;stats['greedy_matches_model']+=len(c)==cost;stats['greedy_loses_model']+=len(c)>cost;stats['prefix_improved_cases']+=pref<cost
        result['stages'][label]={'totals':dict(stats),'by_family':dict(families),'mask_counts':dict(sorted(masks.items())),'non_coordinate_mask_count':sum(k for a,k in masks.items() if a<=0 or a&(a-1))}
    result['seconds']=time.monotonic()-s
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
