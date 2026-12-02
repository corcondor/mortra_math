"""End-to-end model-guided optimization. Never use a teacher to repair model output."""
import argparse, hashlib, json, random, sys, time, statistics
from pathlib import Path
from prepare import read, sha, p, canon, chart, unchart, independent
from rank_drop import actions

def parse(s):
    if not isinstance(s,str):return None
    if '<|channel|>final<|message|>' in s:s=s.rsplit('<|channel|>final<|message|>',1)[-1]
    decoder=json.JSONDecoder()
    for i in reversed([i for i,x in enumerate(s) if x=='{']):
        try:
            a,_=decoder.raw_decode(s[i:]);
            if isinstance(a,dict) and 'op' in a:return a
        except ValueError:pass
    return None

def rollout(row,propose,seed,budget):
    n=row['n'];initial=canon(row['initial']);c,frame=chart(initial,n);target=row['target'];assert independent(initial,n)==target
    trace=[];status='budget';calls=0;tokens=0;begin=time.monotonic()
    for step in range(budget):
        action,meta=propose(c,n,seed,step);action=json.loads(json.dumps(action));calls+=1;tokens+=meta.get('generated_tokens',0)
        if action=={'op':'stop'}:status='stop';break
        d=p.execute(c,n,action)
        if d is None:status='invalid';break
        assert len(d)<len(c) and independent(unchart(d,frame),n)==target
        trace.append(dict(action=action,before=len(c),after=len(d),**meta));c=d
    d=unchart(c,frame);assert independent(d,n)==target
    return dict(id=row['id'],n=n,family=row['family'],initial=len(initial),old_teacher=row['old_teacher'],cost=len(d),status=status,calls=calls,generated_tokens=tokens,seconds=time.monotonic()-begin,trace=trace,certificate=d)

def greedy(c,n,seed,step):
    moves,stats=actions(c,n,seed+1009*step,cap=8,pair_cap=256)
    return (moves[0][1] if moves else {'op':'stop'}),{'candidate_pairs':stats.get('pairs',0),'candidate_witnesses':stats.get('witnesses',0)}
def random_policy(c,n,seed,step):
    moves,stats=actions(c,n,seed+1009*step,cap=8,pair_cap=256)
    return (random.Random(seed+step).choice(moves)[1] if moves else {'op':'stop'}),{'candidate_pairs':stats.get('pairs',0)}
def summarize(rows):
    u=sum(r['initial'] for r in rows);v=sum(r['cost'] for r in rows)
    return dict(n=len(rows),initial=u,cost=v,gain_pct=100*(u-v)/u,valid=sum(r['status']!='invalid' for r in rows),improved=sum(r['cost']<r['initial'] for r in rows),beats_old_teacher=sum(r['cost']<r['old_teacher'] for r in rows),matches_old_teacher=sum(r['cost']==r['old_teacher'] for r in rows),steps=sum(len(r['trace']) for r in rows),calls=sum(r['calls'] for r in rows),generated_tokens=sum(r['generated_tokens'] for r in rows),seconds=sum(r['seconds'] for r in rows),exact_final_certificates=len(rows))
def evaluate(rows,propose,seeds,budget):
    runs=[]
    for seed in seeds:
        rr=[rollout(r,propose,seed+10007*r['id'],budget) for r in rows];runs.append(dict(seed=seed,summary=summarize(rr),rows=rr));print(seed,runs[-1]['summary'],flush=True)
    return runs

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='halo_v9/data/eval.jsonl');ap.add_argument('--out',default='halo_v9/results.json');ap.add_argument('--seeds',type=int,nargs='+',default=[202612031,202612032,202612033]);ap.add_argument('--budget',type=int,default=6);ap.add_argument('--base',default='unsloth/gpt-oss-20b-BF16');ap.add_argument('--sft-model');ap.add_argument('--grpo-model');ap.add_argument('--max-new',type=int,default=192);ap.add_argument('--cpu-only',action='store_true');a=ap.parse_args();assert 1<=a.budget<=12
    rows=read(a.data);manifest=json.loads(Path(a.data).with_name('manifest.json').read_text());assert sha(a.data)==manifest['sha256']['eval.jsonl']
    out={'config':vars(a),'data_sha256':sha(a.data),'results':{}}
    for label,fn in [('greedy',greedy),('random',random_policy)]:out['results'][label]=evaluate(rows,fn,a.seeds,a.budget)
    def save():
        out['summary']={k:{'mean_cost':statistics.mean(x['summary']['cost'] for x in v),'mean_gain_pct':statistics.mean(x['summary']['gain_pct'] for x in v),'mean_valid':statistics.mean(x['summary']['valid'] for x in v),'mean_seconds':statistics.mean(x['summary']['seconds'] for x in v)} for k,v in out['results'].items()};Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(out,separators=(',',':')));print(json.dumps(out['summary'],indent=2),flush=True)
    save()
    if a.cpu_only:
        # Invalid model proposals cannot corrupt the incumbent. No fake model result.
        assert all(rollout(r,lambda *args:(None,{}),1,a.budget)['cost']==len(r['initial']) for r in rows)
        return
    import gc, torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    assert torch.cuda.is_available();assert a.sft_model and a.grpo_model
    out['hardware']=torch.cuda.get_device_name(0)
    for label,path in [('before',a.base),('sft',a.sft_model),('grpo',a.grpo_model)]:
        tokenizer=AutoTokenizer.from_pretrained(path);model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
        def propose(c,n,seed,step):
            torch.manual_seed(seed+step);torch.cuda.manual_seed_all(seed+step)
            text=tokenizer.apply_chat_template(p.prompt(c,n),tokenize=False,add_generation_prompt=True,reasoning_effort='low');inp=tokenizer(text,return_tensors='pt',add_special_tokens=False).to('cuda:0');assert inp['input_ids'].shape[1]+a.max_new<=4096,'prompt exceeds evaluation cap'
            with torch.inference_mode():ids=model.generate(**inp,max_new_tokens=a.max_new,do_sample=True,temperature=.7,pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
            y=ids[0,inp['input_ids'].shape[1]:];s=tokenizer.decode(y,skip_special_tokens=True);return parse(s),{'generated_tokens':len(y)}
        out['results'][label]=evaluate(rows,propose,a.seeds,a.budget);save();del model,tokenizer;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
