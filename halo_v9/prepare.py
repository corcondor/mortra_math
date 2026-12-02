"""Prepare complete, verified Halo SFT and offline GRPO datasets; freeze an independent test."""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'theory_v9'))
import policy as p
from rank_drop import canon, chart, unchart, independent, cert_pack, run
from program import case, lower

def read(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def write(path,rows):Path(path).write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def unpack_prompt(prompt):
    obj=json.loads(prompt[0]['content'].rsplit(' Input: ',1)[-1]) if ' Input: ' in prompt[0]['content'] else json.loads(prompt[0]['content'].rsplit(' Return exactly one JSON object. ',1)[-1])
    return obj['n'],canon(obj['terms'])
def regrade(raw,out):
    # Group identical prompts; one row per prompt, preserving distinct candidate actions.
    unique={}
    for r in raw:
        key=json.dumps(r['prompt'],sort_keys=True);g=unique.setdefault(key,{'prompt':r['prompt'],'actions':{}})
        assert len(r['completions'])==len(r['rewards'])
        for a,old in zip(r['completions'],r['rewards']):
            obj=json.loads(a[0]['content']);n,c=unpack_prompt(r['prompt']);assert abs(p.reward(c,n,obj)-old)<1e-12
            g['actions'][json.dumps(obj,sort_keys=True,separators=(',',':'))]=obj
    sft=[];grpo=[];stats=dict(raw_groups=len(raw),unique_groups=len(unique),valid=0,invalid=0,informative_groups=0,stop_supervised=0,coefficient_comparisons=0)
    for g in unique.values():
        n,c=unpack_prompt(g['prompt']);target=independent(c,n);lo=lower(n,c);u=len(c);evaluated=[]
        for a in g['actions'].values():
            d=p.execute(c,n,a)
            if d is not None:
                assert independent(d,n)==target;stats['valid']+=1;stats['coefficient_comparisons']+=n**3
            else:stats['invalid']+=1
            evaluated.append((a,d))
        improved=any(d is not None and len(d)<u for a,d in evaluated)
        def reward(a,d):
            if d is None:return -1.0
            if a=={'op':'stop'}:return -0.25 if improved else 0.25
            return 0.25+0.75*(u-len(d))/max(1,u-lo)
        rewards=[reward(a,d) for a,d in evaluated];best=max(range(len(rewards)),key=rewards.__getitem__)
        stats['informative_groups']+=improved;stats['stop_supervised']+=evaluated[best][0]=={'op':'stop'}
        msg=lambda a:[{'role':'assistant','content':json.dumps(a,separators=(',',':'))}]
        sft.append({'messages':g['prompt']+msg(evaluated[best][0])})
        grpo.append({'prompt':g['prompt'],'completions':[msg(a) for a,d in evaluated],'rewards':rewards})
        assert len(set(rewards))>1
    write(out/'sft.jsonl',sft);write(out/'offline_grpo.jsonl',grpo);return stats

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='halo_v9/data');ap.add_argument('--train',type=int,default=480);ap.add_argument('--test',type=int,default=96);ap.add_argument('--train-seed',type=int,default=202612030519);ap.add_argument('--test-seed',type=int,default=202612030527);ap.add_argument('--reuse',type=Path);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    raw=a.reuse or out/'raw'
    if not a.reuse:p.make_dataset(raw,a.train,a.train_seed)
    manifest=json.loads((raw/'manifest.json').read_text());assert sha(raw/'offline_grpo.jsonl')==manifest['sha256']['offline_grpo.jsonl'];assert manifest['problems']==a.train and manifest['seed']==a.train_seed
    stats=regrade(read(raw/'offline_grpo.jsonl'),out)
    rng=random.Random(a.test_seed);rows=[];fam=['random','latent_rank','field','cyclic','truncated'];seen=set()
    for i in range(a.test):
        n=8+i%3;f=fam[(i//3)%5];r=case(n,f,rng,rng.randrange(1<<32),64);initial=canon(r['initial']);teacher=canon(r['teacher_certificate']);key=(n,cert_pack(initial,n));assert key not in seen;seen.add(key)
        c,frame=chart(initial,n);target=independent(initial,n);assert independent(teacher,n)==target
        assert independent(unchart(c,frame),n)==target
        rows.append(dict(id=i,n=n,family=f,initial=initial,old_teacher=len(teacher),target=target))
    write(out/'eval.jsonl',rows)
    m=dict(scope='CPU verified data preparation only; no model training',source_manifest=manifest,regraded=stats,train_dims=[4,5,6,7],eval_dims=sorted({r['n'] for r in rows}),test_seed=a.test_seed,test_n=len(rows),exact_tensor_overlap=0,sha256={k:sha(out/k) for k in ('sft.jsonl','offline_grpo.jsonl','eval.jsonl')},seconds=time.monotonic()-start)
    (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
