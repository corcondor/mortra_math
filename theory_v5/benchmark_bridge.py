"""Compare bounded-rank-excursion search with the original V4 certificates."""
import argparse,collections,json,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent.parent;D=ROOT/'theory_v5';sys.path.insert(0,str(ROOT/'theory_v3'))
from benchmark import verify_independent
p=argparse.ArgumentParser();p.add_argument('--budget',type=int,default=2048);p.add_argument('--reps',type=int,default=2);a=p.parse_args();t=time.monotonic()
subprocess.run(['g++','-O3','-std=c++17',str(D/'bridge.cpp'),'-o',str(D/'bridge_search')],check=True)
rows=json.loads((ROOT/'theory_v4/tower_results.json').read_text());assert all(verify_independent(x['tensor'],x['certificate']) for x in rows)
data=[str(len(rows))]+[' '.join(map(str,[x['n'],len(x['certificate'])]+[z for term in x['certificate'] for z in term])) for x in rows]
r=subprocess.run([str(D/'bridge_search'),str(a.budget),str(a.reps)],input='\n'.join(data)+'\n',text=True,capture_output=True,check=True)
results=collections.defaultdict(list)
for line in r.stdout.splitlines():
 i,s,cost,proposals,accepted,improvements,*flat=map(int,line.split());cert=list(zip(flat[::3],flat[1::3],flat[2::3]));assert cost==len(cert)<=rows[i]['after'];assert verify_independent(rows[i]['tensor'],cert),(i,s);results[i].append(dict(seed=s,cost=cost,proposals=proposals,accepted=accepted,improvements=improvements,certificate=cert))
groups=collections.defaultdict(lambda:dict(n=0,before=0,after=0,improved=0));out=[]
for i,x in enumerate(rows):
 runs=results[i];assert len(runs)==a.reps;best=min(runs,key=lambda z:z['cost']);g=groups[x['family']];g['n']+=1;g['before']+=x['after'];g['after']+=best['cost'];g['improved']+=best['cost']<x['after'];out.append(dict(id=i,n=x['n'],family=x['family'],before=x['after'],runs=runs))
s=dict(config=vars(a),groups=dict(groups),certificates_verified=len(rows)*(1+a.reps),coefficients_verified=sum(x['n']**3 for x in rows)*(1+a.reps),proposals=sum(y['proposals'] for z in out for y in z['runs']),seconds=time.monotonic()-t)
(D/'bridge_results.json').write_text(json.dumps(out,separators=(',',':')));(D/'bridge_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
