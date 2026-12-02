"""General GL(n,2) moving frames, jointly scheduling all tensor modes.
The output frame is the inverse-coordinate column basis, hence dual CX direction.
"""
import json,random,time
from parity_walk import *

def schedule(terms,n,seed,temperature=0,lookahead=0.05,order=None):
 rng=random.Random(seed);r=len(terms);basis=[[1<<i for i in range(n)] for _ in range(3)];coord=[[t[k] for t in terms] for k in range(3)];left=list(range(r));g=[];seq=[]
 def cx(k,i,j):
  # Replace basis vector i by basis[i] xor basis[j]. For the output
  # frame (columns of inverse coordinate transform) transpose the gate.
  g.append(('CX',k*n+(i if k==2 else j),k*n+(j if k==2 else i)))
  basis[k][i]^=basis[k][j]
 while left:
  if order is None:
   # Price all remaining terms in the current three frames. Randomized
   # restricted candidate list gives reproducible restarts.
   scored=sorted((sum(weight(coord[k][i]) for k in range(3)),i) for i in left)
   idx=rng.choice(scored[:min(len(scored),1+temperature)])[1]
  else:idx=order[len(seq)]
  left.remove(idx);seq.append(idx);piv=[]
  for k in range(3):
   v=coord[k][idx];ps=list(bits(v));assert ps
   def cost(p):
    delta=v^(1<<p)
    # Penalize expected growth of remaining coefficients; favor canonical
    # basis vectors on the final steps to limit restoration overhead.
    future=sum((coord[k][i]^delta).bit_count()-coord[k][i].bit_count() for i in left if coord[k][i]>>p&1)
    back=terms[idx][k].bit_count()-basis[k][p].bit_count()
    return lookahead*future+(0.05+0.5/(1+len(left)))*back+rng.random()*1e-6
   p=min(ps,key=cost);delta=v^(1<<p);piv.append(p)
   for j in bits(delta):cx(k,p,j)
   assert basis[k][p]==terms[idx][k]
   for i in left:
    if coord[k][i]>>p&1:coord[k][i]^=delta
  g.append(('CCX',piv[0],n+piv[1],2*n+piv[2]))
 # Gaussian elimination, preserving all already restored columns/rows.
 for k in range(3):
  for i in range(n):
   if not basis[k][i]>>i&1:
    j=next(j for j in range(i+1,n) if basis[k][j]>>i&1)
    cx(k,i,j)
   for j in range(n):
    if j!=i and basis[k][j]>>i&1:cx(k,j,i)
  assert basis[k]==[1<<i for i in range(n)]
 return g,seq

def run_portfolio(terms,T,n,seed,restarts=64):
 order,m=optimize(terms,seed,24);base=synth(terms,order,n);old=verify_gates(base,n,T);best=base;best_seq=order;best_config=None;best_cost=old['cx'];trial=0
 for i in range(restarts):
  config=dict(seed=seed*10000+i,temperature=i%5,lookahead=(0.,.005,.02,.05,.15,.5)[i%6],order=order if i%7==0 else None)
  g,seq=schedule(terms,n,**config);q=verify_gates(g,n,T);trial+=1
  if q['cx']<best_cost:best=g;best_cost=q['cx'];best_seq=seq;best_config={k:v for k,v in config.items() if k!='order'}|{'fixed_order':config['order'] is not None}
 return best,best_seq,dict(shear=old,moving=verify_gates(best,n,T),config=best_config,trials=trial)

def run(cases=12,restarts=64):
 terms,T=seed_cert();rows=[];t=time.monotonic()
 for case in range(cases+1):
  if case==0:c=terms;target=T
  else:
   rng=random.Random(202612300+case);A,B,C=(random_gl(12,rng) for _ in range(3));c=[(trans(A,a),trans(B,b),mv(C,z)) for a,b,z in terms];k=cert_pack(c,12);target=[[(k>>(12*(i*12+j)))&4095 for j in range(12)] for i in range(12)]
  s=time.monotonic();g,seq,m=run_portfolio(c,target,12,case,restarts);row=dict(case=case,**m,seconds=time.monotonic()-s);rows.append(row);print(json.dumps(row),flush=True)
  if case==0:(ROOT/'theory_v7'/'qcc_moving_schedule.json').write_text(json.dumps(dict(order=seq,gates=g),separators=(',',':')))
 out=dict(rows=rows,n=len(rows),cx_shear=sum(r['shear']['cx'] for r in rows),cx_moving=sum(r['moving']['cx'] for r in rows),ccx=sum(r['moving']['ccx'] for r in rows),trials=sum(r['trials'] for r in rows),coefficients_checked=(restarts+2)*1728*len(rows),seconds=time.monotonic()-t)
 (ROOT/'theory_v7'/'moving_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
if __name__=='__main__':run()
