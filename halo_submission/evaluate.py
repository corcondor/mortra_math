"""Evaluate a public base and public PEFT adapter with the same frozen prompts.
Run inside the official Halo image. GPU execution is not yet verified.
"""
import argparse, contextlib, json, statistics, time
from pathlib import Path
from prepare import load,score,env


def evaluate(model,tokenizer,rows,seed,device,temperature,max_new):
    import torch
    results=[]; t=time.monotonic()
    for i,r in enumerate(rows):
        torch.manual_seed(seed+i)
        torch.cuda.manual_seed_all(seed+i)
        prompt=tokenizer.apply_chat_template(r['messages'][:1],tokenize=False,add_generation_prompt=True,reasoning_effort='low')
        inputs=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).to(device)
        assert inputs['input_ids'].shape[1]<=4096, 'Eval prompt too long; refusing truncation'
        with torch.inference_mode():
            y=model.generate(**inputs,max_new_tokens=max_new,do_sample=True,temperature=temperature,pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,use_cache=True)
        completion=tokenizer.decode(y[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        _,raw=score(r,env.parse(completion)); initial=r['initial_cost']; chosen=min(initial,raw) if raw is not None else initial
        results.append(dict(i=i,n=r['n'],family=r['family'],initial=initial,raw_cost=raw,deployed=chosen,teacher=r['teacher_cost'],completion=completion))
    u=sum(x['initial'] for x in results); d=sum(x['deployed'] for x in results)
    return dict(seed=seed,n=len(rows),valid=sum(x['raw_cost'] is not None for x in results),initial=u,deployed=d,teacher=sum(x['teacher'] for x in results),gain_pct=100*(u-d)/u,beats_teacher=sum(x['raw_cost'] is not None and x['raw_cost']<x['teacher'] for x in results),seconds=time.monotonic()-t,rows=results)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='unsloth/gpt-oss-20b-BF16');p.add_argument('--adapter',required=True);p.add_argument('--data',default='halo_submission/data/eval.jsonl');p.add_argument('--seeds',nargs='+',type=int,default=[202612401,202612402,202612403]);p.add_argument('--max-new',type=int,default=512);p.add_argument('--temperature',type=float,default=.7);p.add_argument('--out',default='halo_submission/eval_results.json');a=p.parse_args()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    assert torch.cuda.is_available(),'GPU required'
    rows=load(Path(a.data));tokenizer=AutoTokenizer.from_pretrained(a.model);base=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa');model=PeftModel.from_pretrained(base,a.adapter);model.eval();out={'config':vars(a),'hardware':torch.cuda.get_device_name(0),'before':[],'after':[]}
    for seed in a.seeds:
        with model.disable_adapter():out['before'].append(evaluate(model,tokenizer,rows,seed,'cuda:0',a.temperature,a.max_new))
        out['after'].append(evaluate(model,tokenizer,rows,seed,'cuda:0',a.temperature,a.max_new))
        Path(a.out).write_text(json.dumps(out,indent=2))
    out['summary']={k:{'mean_gain_pct':statistics.mean(x['gain_pct'] for x in out[k]),'mean_valid':statistics.mean(x['valid'] for x in out[k]),'mean_cost':statistics.mean(x['deployed'] for x in out[k])} for k in ('before','after')}
    Path(a.out).write_text(json.dumps(out,indent=2));print(json.dumps(out['summary'],indent=2))
if __name__=='__main__':main()
