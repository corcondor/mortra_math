"""Export compositional GF(2) tasks to Halo SFT/offline GRPO; CPU verified labels."""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'theory_v6'))
import program as env

def tensor(n,cert):
    T=[[0]*n for _ in range(n)]
    for a,b,c in cert:
        assert all(type(v) is int and 0<v<1<<n for v in (a,b,c))
        for i in range(n):
            if a>>i&1:
                for j in range(n):
                    if b>>j&1:T[i][j]^=c
    return T

def score(r,steps,target=None):
    n=r['n'];initial=r['initial'];result=env.execute(n,initial,steps)
    if result is None:return -1.,None
    c,_=result
    assert tensor(n,c)==(target if target is not None else tensor(n,initial))
    u,l=len(initial),r['lower'];cost=len(c);assert cost>=l
    return .25+.75*max(-1.,min(1.,(u-cost)/max(1,u-l))),cost

def dump(p,rows):
    p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))

def load(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def encode(s):return json.dumps({'steps':s},separators=(',',':'))
def make_group(row,seed,proposals):
    rng=random.Random(seed);n=row['n'];target=tensor(n,row['initial']);t=row['teacher_steps'];options=[[],t]+[t[:i] for i in range(1,len(t))]
    for _ in range(proposals):
        steps=[]
        for _ in range(rng.randint(1,4)):
            B=[];size=rng.randint(1,min(4,n))
            while len(B)<size:
                q=rng.randrange(1,1<<n)
                if len(env.basis(B+[q]))>len(B):B.append(q)
            steps.append([rng.randrange(3),*B])
        options.append(steps)
    options.append([[3,1]]) # explicit invalid negative
    uniq={encode(s):s for s in options};evaluated=[(text,*score(row,s,target)) for text,s in uniq.items()]
    assert score(row,t,target)[1]==row['teacher_cost']
    valid=sorted([x for x in evaluated if x[2] is not None],key=lambda x:(-x[1],x[0]));bad=[x for x in evaluated if x[2] is None];assert valid and bad
    chosen=list(dict.fromkeys(valid[:4]+valid[-3:]+bad[:1]));rng.shuffle(chosen);prompt=row['messages'][:1]
    sft={'messages':prompt+[{'role':'assistant','content':valid[0][0]}]}
    grpo={'prompt':prompt,'completions':[[{'role':'assistant','content':x[0]}] for x in chosen],'rewards':[x[1] for x in chosen]}
    assert len(set(grpo['rewards']))>1
    return sft,grpo,dict(valid=len(valid),invalid=len(bad),best=valid[0][2],signal=len(set(x[2] for x in valid))>1,group_size=len(chosen))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='halo_submission/data');p.add_argument('--train',type=int,default=1200);p.add_argument('--test',type=int,default=96);p.add_argument('--samples',type=int,default=24);p.add_argument('--seed',type=int,default=202612300);p.add_argument('--proposals',type=int,default=24);p.add_argument('--reuse-smoke',action='store_true');a=p.parse_args();d=Path(a.out);d.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if a.reuse_smoke:
        train=load(ROOT/'theory_v6/program_smoke/train.jsonl');test=load(ROOT/'theory_v6/program_smoke/test.jsonl')
    else:
        train,_=env.generate(a.train,[4,5,6,7],a.seed,a.samples,d/'raw_train.jsonl');test,_=env.generate(a.test,[8,9,10],a.seed+1,a.samples*2,d/'raw_test.jsonl')
    def ids(rows):return {(r['n'],json.dumps(tensor(r['n'],r['initial']),separators=(',',':'))) for r in rows}
    assert not ids(train)&ids(test);assert len(ids(train))==len(train) and len(ids(test))==len(test)
    assert not {r['n'] for r in train}&{r['n'] for r in test}
    sft=[];groups=[];stats=[]
    for i,r in enumerate(train):
        s,g,m=make_group(r,a.seed+i,a.proposals);sft.append(s);groups.append(g);stats.append(m)
    for r in test:assert score(r,r['teacher_steps'])[1]==r['teacher_cost']
    dump(d/'sft.jsonl',sft);dump(d/'offline_grpo.jsonl',groups);dump(d/'eval.jsonl',test)
    manifest={'scope':'CPU verified labels; no GPU training','config':vars(a),'train_n':len(train),'eval_n':len(test),'train_dims':sorted({r['n'] for r in train}),'eval_dims':sorted({r['n'] for r in test}),'duplicate_exact_tensors':0,'verified_train_candidates':sum(x['valid'] for x in stats),'rejected_train_candidates':sum(x['invalid'] for x in stats),'groups_with_valid_cost_signal':sum(x['signal'] for x in stats),'groups_with_distinct_rewards':len(groups),'mean_group_size':sum(x['group_size'] for x in stats)/len(groups),'train_initial':sum(r['initial_cost'] for r in train),'train_best':sum(x['best'] for x in stats),'eval_initial':sum(r['initial_cost'] for r in test),'eval_teacher':sum(r['teacher_cost'] for r in test),'eval_teacher_verified':len(test),'sha256':{f:hashlib.sha256((d/f).read_bytes()).hexdigest() for f in ('sft.jsonl','offline_grpo.jsonl','eval.jsonl')},'seconds':time.monotonic()-start}
    (d/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
