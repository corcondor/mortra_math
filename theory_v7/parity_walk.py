"""Joint primal/dual parity scheduling for exact bilinear accumulators.
No ancillas, measurements or phase gates. All transforms return to identity.
"""
import argparse,itertools,json,random,time,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'theory_v6'),str(ROOT/'theory_v3')]
from gauge import cert_pack,pack
from structure import random_gl,trans,mv
MASKS=(112,135,197,330,332,419,484,668,678,731,831,866,1040,1488,1587,1592,1634,1704,1803,1868,1890,1906,2054,2224,2380,2480,2582,2608,2640,2709,2765,2838,2916,2919,2940,2981,3029,3040,3188,3326,3420,4050)
SOURCE='https://github.com/corcondor/gvqcc/blob/436e90528fa12c7bc86eccbe5b0201429904b1d1/research/q36c_27stage_quotient/quotient_audit.py'
def mul(a,b):
 z=0
 while b:
  if b&1:z^=a
  a<<=1;b>>=1
  if a&4096:a^=0x1053
 return z
def seed_cert():
 ij=list(itertools.combinations(range(12),2))+[(i,i) for i in range(12)]
 def vec(a):return sum(((a>>i)&1)*((a>>j)&1)<<k for k,(i,j) in enumerate(ij))
 piv={}
 for j,a in enumerate(MASKS):
  v=vec(a);c=1<<j
  while v:
   k=v.bit_length()-1
   if k not in piv:piv[k]=(v,c);break
   q,r=piv[k];v^=q;c^=r
  assert v
 cols=[]
 for k in range(12):
  v=sum(((mul(1<<i,1<<j)>>k)&1)<<l for l,(i,j) in enumerate(ij));c=0
  while v:
   a,b=piv[v.bit_length()-1];v^=a;c^=b
  cols.append(c)
 terms=[(a,a,sum(((c>>i)&1)<<j for j,c in enumerate(cols))) for i,a in enumerate(MASKS)]
 T=[[mul(1<<i,1<<j) for j in range(12)] for i in range(12)]
 assert cert_pack(terms,12)==pack(T,12)
 return terms,T
def bits(x):
 while x:
  y=x&-x;yield y.bit_length()-1;x^=y
def weight(m):return m.bit_count()-1
def best_pivots(seq):
 """Exact DP for fixed order in the single-pivot shear frame class."""
 a=seq[0];dp={p:weight(a) for p in bits(a)};prev=[]
 for b in seq[1:]:
  p0=min(dp,key=dp.get);switch=dp[p0]+weight(a)+weight(b);stay=(a^b).bit_count();nd={};par={}
  for q in bits(b):
   if q in dp and dp[q]+stay<=switch:nd[q]=dp[q]+stay;par[q]=q
   else:nd[q]=switch;par[q]=p0
  prev.append(par);dp=nd;a=b
 p=min(dp,key=dp.get);cost=dp[p]+weight(a);path=[p]
 for par in reversed(prev):path.append(par[path[-1]])
 return cost,path[::-1]
def exact(terms,order):
 paths=[];cost=0
 for k in range(3):
  c,p=best_pivots([terms[i][k] for i in order]);cost+=c;paths.append(p)
 return cost,paths
def optimize(terms,seed=0,restarts=32):
 r=len(terms);start=r;rng=random.Random(seed);W=[sum(weight(a) for a in t) for t in terms]+[0];D=[[0]*(r+1) for _ in range(r+1)]
 for i in range(r):
  D[start][i]=D[i][start]=W[i]
  for j in range(i):D[i][j]=D[j][i]=sum((a^b).bit_count() if a&b else weight(a)+weight(b) for a,b in zip(terms[i],terms[j]))
 order=list(range(r));initial=exact(terms,order)[0];best=(initial,order);greedy=None
 for k in range(restarts):
  path=[];remaining=set(range(r));p=start
  while remaining:
   q=sorted(remaining,key=lambda i:(D[p][i],i));i=q[0] if k==0 else rng.choice(q[:min(len(q),1+(k%4))]);path.append(i);remaining.remove(i);p=i
  value=exact(terms,path)[0]
  if k==0:greedy=value
  if value<best[0]:best=(value,path[:])
  for _ in range(20):
   gain=0;move=None
   for i in range(r-1):
    a=start if i==0 else path[i-1];b=path[i]
    for j in range(i+1,r):
     c=path[j];d=start if j==r-1 else path[j+1];g=D[a][b]+D[c][d]-D[a][c]-D[b][d]
     if g>gain:gain=g;move=(i,j)
   if move is None:break
   i,j=move;path[i:j+1]=reversed(path[i:j+1])
  value=exact(terms,path)[0]
  if value<best[0]:best=(value,path[:])
 path=best[1][:];cost=best[0]
 for _ in range(8*r):
  i,j=sorted(rng.sample(range(r),2));candidate=path[:];candidate[i:j+1]=reversed(candidate[i:j+1]);v=exact(terms,candidate)[0]
  if v<cost:path=candidate;cost=v
 return path,dict(independent=2*sum(W[:-1]),source_order_dp=initial,nearest_neighbor_dp=greedy,joint=cost,restarts=restarts)
def synth(terms,order,n,independent=False):
 _,paths=exact(terms,order);g=[];frames=[None]*3
 def shear(axis,m,p):
  for j in bits(m):
   if j!=p:g.append(('CX',axis*n+(p if axis==2 else j),axis*n+(j if axis==2 else p)))
 for h,i in enumerate(order):
  for k in range(3):
   a=terms[i][k];p=paths[k][h];old=frames[k]
   if old and old[1]==p and not independent:shear(k,a^old[0],p)
   else:
    if old:shear(k,*old)
    shear(k,a,p)
   frames[k]=(a,p)
  g.append(('CCX',paths[0][h],n+paths[1][h],2*n+paths[2][h]))
 for k,f in enumerate(frames):
  if f:shear(k,*f)
 return g
def verify_gates(g,n,T):
 # Exact symbolic propagation: x_i,y_j,z_k and independent x_i*y_j coefficients.
 v=[1<<i for i in range(3*n)];depth=[0]*(3*n);counts=Counter()
 for op,*q in g:
  assert len(q)==len(set(q)) and all(0<=i<3*n for i in q)
  counts[op]+=1;d=1+max(depth[i] for i in q)
  for i in q:depth[i]=d
  if op=='CX':a,b=q;v[b]^=v[a]
  else:
   a,b,c=q;assert a<n<=b<2*n<=c and v[a]>>n==0 and v[b]&~(((1<<n)-1)<<n)==0
   v[c]^=sum(1<<(3*n+i*n+j) for i in bits(v[a]) for j in bits(v[b]>>n))
 assert v[:2*n]==[1<<i for i in range(2*n)]
 for k in range(n):assert v[2*n+k]==(1<<(2*n+k))^sum(1<<(3*n+i*n+j) for i in range(n) for j in range(n) if T[i][j]>>k&1)
 return dict(cx=counts['CX'],ccx=counts['CCX'],qubits=3*n,depth=max(depth),coefficient_checks=n**3)
def run(restarts=32,cases=12):
 terms,T=seed_cert();rows=[];t=time.monotonic()
 for case in range(cases+1):
  if case==0:c=terms;target=T
  else:
   rng=random.Random(202612300+case);A,B,C=(random_gl(12,rng) for _ in range(3));c=[(trans(A,a),trans(B,b),mv(C,z)) for a,b,z in terms];k=cert_pack(c,12);target=[[(k>>(12*(i*12+j)))&4095 for j in range(12)] for i in range(12)]
  s=time.monotonic();order,m=optimize(c,case,restarts);g=synth(c,order,12);base=synth(c,list(range(len(c))),12,True);q=verify_gates(g,12,target);b=verify_gates(base,12,target);assert q['cx']==m['joint'] and b['cx']==m['independent'];row=dict(case=case,**m,baseline=b,optimized=q,seconds=time.monotonic()-s);rows.append(row)
  if case==0:
   out=ROOT/'theory_v7';(out/'qcc_seed_certificate.json').write_text(json.dumps(dict(source=SOURCE,terms=c,tensor=target),indent=2));(out/'qcc_seed_schedule.json').write_text(json.dumps(dict(order=order,gates=g),separators=(',',':')))
  print(json.dumps(row),flush=True)
 summary=dict(source=SOURCE,rows=rows,n=len(rows),cx_before=sum(x['baseline']['cx'] for x in rows),cx_after=sum(x['optimized']['cx'] for x in rows),ccx_before=sum(x['baseline']['ccx'] for x in rows),ccx_after=sum(x['optimized']['ccx'] for x in rows),source_order_dp=sum(x['source_order_dp'] for x in rows),nearest_neighbor_dp=sum(x['nearest_neighbor_dp'] for x in rows),coefficient_checks=2*sum(x['optimized']['coefficient_checks'] for x in rows),seconds=time.monotonic()-t)
 (ROOT/'theory_v7'/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--restarts',type=int,default=32);p.add_argument('--cases',type=int,default=12);a=p.parse_args();run(**vars(a))
