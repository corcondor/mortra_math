"""Refuse training with missing/corrupted data or truncated sequences."""
import argparse,json
from pathlib import Path
from prepare import read,sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--halo-root',required=True);p.add_argument('--model',default='unsloth/gpt-oss-20b-BF16');a=p.parse_args();d=Path(a.data);root=Path(a.halo_root);m=json.loads((d/'manifest.json').read_text())
 for k,v in m['sha256'].items():assert sha(d/k)==v,(k,'hash mismatch')
 from transformers import AutoTokenizer
 t=AutoTokenizer.from_pretrained(a.model);sft=(root/'jinja-templates/gpt-oss/gpt-oss-multiturn.jinja').read_text();rl=(root/'jinja-templates/gpt-oss/gpt-oss-harmony.jinja').read_text()
 def length(messages,template,gen=False):return len(t.apply_chat_template(messages,chat_template=template,tokenize=True,add_generation_prompt=gen,reasoning_effort='low'))
 amax=max(length(r['messages'],sft) for r in read(d/'sft.jsonl'));pmax=0;cmax=0
 for r in read(d/'offline_grpo.jsonl'):
  n=length(r['prompt'],rl,True);pmax=max(pmax,n)
  for c in r['completions']:cmax=max(cmax,length(r['prompt']+c,rl)-n)
 assert amax<=2048 and pmax<=1536 and cmax<=256,(amax,pmax,cmax)
 print(json.dumps(dict(sft_tokens_max=amax,prompt_tokens_max=pmax,completion_delta_max=cmax,verified_hashes=m['sha256'])))
if __name__=='__main__':main()
