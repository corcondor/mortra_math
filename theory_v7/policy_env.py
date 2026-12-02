"""Verifier-backed action space: arbitrary term permutation and pivot choices.
A policy must generate a whole reversible computation, not a macro index.
All input/output frames are restored by a deterministic elimination tail.
No GPU training is run here.
"""
import argparse,json,random,time
from moving_frame import *
from structure import quotient_cert,irreducible

def program_from_gates(seq,g,n):
 return [[i,a,b-n,c-2*n] for i,(_,a,b,c) in zip(seq,(x for x in g if x[0]=='CCX'))]

def execute(terms,n,program):
 r=len(terms)
 if not isinstance(program,list) or len(program)!=r:return None
 B=[[1<<j for j in range(n)] for _ in range(3)];coord=[[t[k] for t in terms] for k in range(3)];left=set(range(r));g=[]
 def cx(k,i,j):
  g.append(('CX',k*n+(i if k==2 else j),k*n+(j if k==2 else i)));B[k][i]^=B[k][j]
 for a in program:
  if not isinstance(a,list) or len(a)!=4 or any(type(x) is not int for x in a):return None
  idx,*piv=a
  if idx not in left or any(not 0<=p<n for p in piv):return None
  left.remove(idx)
  for k,p in enumerate(piv):
   v=coord[k][idx]
   if not v>>p&1:return None
   d=v^(1<<p)
   for j in bits(d):cx(k,p,j)
   assert B[k][p]==terms[idx][k]
   for i in left:
    if coord[k][i]>>p&1:coord[k][i]^=d
  g.append(('CCX',piv[0],n+piv[1],2*n+piv[2]))
 for k in range(3):
  for i in range(n):
   if not B[k][i]>>i&1:cx(k,i,next(j for j in range(i+1,n) if B[k][j]>>i&1))
   for j in range(n):
    if j!=i and B[k][j]>>i&1:cx(k,j,i)
 assert all(b==[1<<i for i in range(n)] for b in B)
 return g

def parse(text):
 if not isinstance(text,str):return None
 decoder=json.JSONDecoder()
 for i in reversed([i for i,c in enumerate(text) if c=='{']):
  try:
   p,_=decoder.raw_decode(text[i:])
   if isinstance(p,dict) and set(p)=={'actions'}:return p['actions']
  except ValueError:pass
 return None

def reward(terms,n,fixed_cx,text):
 g=execute(terms,n,parse(text))
 if g is None:return -1.
 c=sum(x[0]=='CX' for x in g)
 # Fixed rank and width. Positive reward for beating the fixed feasible policy.
 return 1.+(fixed_cx-c)/max(1,fixed_cx,c)

def build_case(terms,n,seed,trials,family):
 packed=cert_pack(terms,n);T=[[(packed>>(n*(i*n+j)))&((1<<n)-1) for j in range(n)] for i in range(n)]
 g,seq=schedule(terms,n,seed,temperature=0,lookahead=.05);fixed=verify_gates(g,n,T)['cx'];best=(fixed,g,seq)
 for i in range(trials):
  g,seq=schedule(terms,n,seed*100+i,temperature=i%4,lookahead=(.005,.02,.05,.15,.5)[i%5]);c=sum(x[0]=='CX' for x in g)
  if c<best[0]:best=(c,g,seq)
 actions=program_from_gates(best[2],best[1],n);g=execute(terms,n,actions);assert g==best[1];assert verify_gates(g,n,T)['cx']==best[0]
 prompt=('Optimize a GF(2) bilinear accumulator. Each term [a,b,c] is a bit-mask triple. The state in each of three frames starts as the standard basis. Choose an unprocessed term and a pivot for each of its three masks. Express each mask in its current frame; its pivot coordinate must be 1. Replace that pivot basis vector by the mask using XOR of other basis vectors, apply CCX to the three pivots, and keep the updated frames. After all terms the executor restores every frame by Gaussian elimination. Minimize total CX including restoration, with CCX and width fixed. Return JSON {"actions":[[term_index,pivot_x,pivot_y,pivot_z],...]}, all indices zero-based. '+json.dumps({'n':n,'terms':terms},separators=(',',':')))
 answer=json.dumps({'actions':actions},separators=(',',':'))
 assert reward(terms,n,fixed,answer)>=1 and reward(terms,n,fixed,'{"actions":[]}')==-1.
 return dict(n=n,family=family,seed=seed,terms=terms,fixed_cx=fixed,teacher_cx=best[0],ccx=len(terms),teacher_actions=actions,messages=[{'role':'user','content':prompt},{'role':'assistant','content':answer}])

def run(train=96,test=24,trials=16):
 D=ROOT/'theory_v7';rng=random.Random(202612310);s,T=seed_cert();sets={};start=time.monotonic()
 for split,count in [('train',train),('test',test)]:
  rows=[]
  for i in range(count):
   if split=='train':
    n=(4,5,6,7,8)[i%5];f=('field','truncated','cyclic','random_rank')[i%4]
    if f=='random_rank':c=[tuple(rng.randrange(1,1<<n) for k in range(3)) for j in range(2*n+3)]
    else:p=irreducible(n,rng) if f=='field' else (1<<n)|(f=='cyclic');c=quotient_cert(p,2)
   else:n=12;f='qcc_seed_basis_variant';c=s
   A,B,C=(random_gl(n,rng) for _ in range(3));c=[(trans(A,a),trans(B,b),mv(C,z)) for a,b,z in c]
   rows.append(build_case(c,n,rng.randrange(1<<30),trials,f))
  with (D/(split+'_policy.jsonl')).open('w') as f:
   for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
  sets[split]=dict(n=len(rows),fixed=sum(r['fixed_cx'] for r in rows),teacher=sum(r['teacher_cx'] for r in rows),improved=sum(r['teacher_cx']<r['fixed_cx'] for r in rows),ccx=sum(r['ccx'] for r in rows),dims=sorted({r['n'] for r in rows}),verified_teacher_programs=len(rows))
 print(sets);out=dict(sets=sets,trials=trials,seconds=time.monotonic()-start,scope='Deterministic search teacher, no trained-model evaluation; QCC held out by dimension, not independent tensor orbit.');(D/'policy_summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=96);p.add_argument('--test',type=int,default=24);p.add_argument('--trials',type=int,default=16);run(**vars(p.parse_args()))
