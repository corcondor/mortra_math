"""State-relative one-step program generation. Rewards run exact algebra.
Training data contains synthetic training dimensions only; fresh benchmark held out.
The generated JSONL is compatible with Halo SFT and offline GRPO (not training itself).
"""
import argparse, random, json, time, collections, hashlib
from pathlib import Path
from rank_drop import *
from program import case

def execute(c,n,a):
    if not isinstance(a,dict):return None
    if a=={'op':'stop'}:return c
    k=a.get('axis')
    if type(k) is not int or not 0<=k<3:return None
    if set(a)=={'op','axis'} and a['op']=='regroup':
        d=canon(build(grouping(c,k,n),k,n));return d if len(d)<len(c) else None
    if set(a)!={'op','axis','a','b','us'} or a['op']!='extract':return None
    x,y,us=a['a'],a['b'],a['us']
    if type(x) is not int or type(y) is not int or not 0<x<1<<n or not 0<y<1<<n:return None
    if not isinstance(us,list) or not 2<=len(us)<=len(c) or any(type(u) is not int or not 0<u<1<<n for u in us):return None
    d=apply_extraction(c,n,k,x,y,us)
    return d if d is not None and len(d)<len(c) else None

def reward(c,n,a):
    d=execute(c,n,a)
    if d is None:return -1.0
    return 0.25+0.75*(len(c)-len(d))/max(1,len(c))

def prompt(c,n):
    # Terms are encoded in the fixed intrinsic chart. No teacher costs or actions are shown.
    return [{'role':'user','content':('Choose one exact GF(2) bilinear tensor rewrite. The factors are in a fixed intrinsic chart. '
      'Each triple represents (linear form a)*(linear form b)*output mask c. For axis k, group terms by factor u on that axis and form matrices M_u on cyclic remaining axes. '
      'An extraction {"op":"extract","axis":k,"a":a,"b":b,"us":[u,v,...]} is legal only if each selected M_u decreases rank by one after XOR with outer(a,b). '
      'The executor XORs that outer product into the selected matrices and adds the same product at factor XOR(us), then rank-factorizes all matrices. '
      'Use {"op":"regroup","axis":k} to regroup one axis or {"op":"stop"} to stop. Non-STOP actions must strictly reduce cost. Return exactly one JSON object. '+json.dumps({'n':n,'terms':c},separators=(',',':')))}]

def make_dataset(out,count,seed):
    d=Path(out);d.mkdir(parents=True,exist_ok=True);r=random.Random(seed);st=time.monotonic();families=['random','latent_rank','field','cyclic','truncated'];states=0;valid=0;invalid=0;groups=0;lowered=0;src_hash=hashlib.sha256();stop=0
    with (d/'sft.jsonl').open('w') as sf,(d/'offline_grpo.jsonl').open('w') as gf:
        for i in range(count):
            n=4+i%4;f=families[(i//4)%5];t=case(n,f,r,r.randrange(1<<32),12);c,_=chart(t['initial'],n);src_hash.update(str(cert_pack(c,n)).encode()+b'\n')
            for depth in range(6):
                moves,_=actions(c,n,seed+i*1009+depth,cap=8,pair_cap=128)
                candidates=[];seen=set();
                for q,a in moves:
                    a=json.loads(json.dumps(a));s=json.dumps(a,separators=(',',':'),sort_keys=True)
                    if s in seen:continue
                    seen.add(s);got=execute(c,n,a);assert got==q and cert_pack(got,n)==cert_pack(c,n)
                    candidates.append((a,q));valid+=1
                # Include STOP at each state and an actually invalid proposal for contrast.
                candidates.append(({'op':'stop'},c));valid+=1
                candidates.append(({'op':'extract','axis':0,'a':1,'b':1,'us':[1,1]},None));invalid+=1
                vals=[reward(c,n,a) for a,q in candidates];assert vals[-1]==-1
                best_i=max(range(len(vals)),key=vals.__getitem__);a,q=candidates[best_i]
                p=prompt(c,n);completion=lambda a:[{'role':'assistant','content':json.dumps(a,separators=(',',':'))}]
                sf.write(json.dumps({'messages':p+completion(a)},separators=(',',':'))+'\n')
                gf.write(json.dumps({'prompt':p,'completions':[completion(a) for a,q in candidates],'rewards':vals},separators=(',',':'))+'\n')
                states+=1;groups+=1
                if q==c:stop+=1;break
                lowered+=len(c)-len(q);c=q
            if (i+1)%60==0:print('problems',i+1,'states',states,flush=True)
    s=dict(problems=count,dimensions=[4,5,6,7],seed=seed,states=states,grpo_groups=groups,valid_candidates=valid,invalid_negative_controls=invalid,stop_targets=stop,aggregate_reductions=lowered,normalized_tensor_stream_sha256=src_hash.hexdigest(),seconds=time.monotonic()-st,scope='Verified teacher trajectories; no model training. One-step action space, not a finite prelisted macro. No old/fresh evaluation data used.',sha256={name:hashlib.sha256((d/name).read_bytes()).hexdigest() for name in ['sft.jsonl','offline_grpo.jsonl']})
    (d/'manifest.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='theory_v9/training');p.add_argument('--count',type=int,default=480);p.add_argument('--seed',type=int,default=202612030519);make_dataset(**vars(p.parse_args()))
