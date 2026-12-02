"""Replay V4 tensors and independently verify all returned certificates."""
import argparse, collections, json, pathlib, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'theory_v3'))
from benchmark import verify_independent

def main():
    p=argparse.ArgumentParser();p.add_argument('--budget',type=int,default=1024);p.add_argument('--reps',type=int,default=3);a=p.parse_args();t=time.monotonic()
    root=ROOT/'theory_v5';exe=root/'flip_search';subprocess.run(['g++','-O3','-std=c++17',str(root/'flip.cpp'),'-o',str(exe)],check=True)
    rows=json.loads((ROOT/'theory_v4/tower_results.json').read_text());assert all(verify_independent(x['tensor'],x['certificate']) for x in rows)
    data=[str(len(rows))]+[' '.join(map(str,[x['n'],len(x['certificate'])]+[z for term in x['certificate'] for z in term])) for x in rows]
    r=subprocess.run([str(exe),str(a.budget),str(a.reps)],input='\n'.join(data)+'\n',text=True,capture_output=True,check=True)
    out=[];groups=collections.defaultdict(lambda:dict(n=0,base=0,normalized=0,random=0,guided=0,portfolio=0,improved=0));byseed=collections.defaultdict(lambda:dict(random=0,guided=0,random_proposals=0,guided_proposals=0,random_steps=0,guided_steps=0));lookup=collections.defaultdict(list)
    for line in r.stdout.splitlines():
        i,s,g,base,cost,proposals,steps,improvements,*flat=map(int,line.split());cert=list(zip(flat[::3],flat[1::3],flat[2::3]));x=rows[i];assert cost==len(cert) and cost<=base<=x['after'];assert verify_independent(x['tensor'],cert),(i,s,g);z=dict(seed=s,guided=bool(g),normalized=base,cost=cost,proposals=proposals,steps=steps,improvements=improvements,certificate=cert);lookup[i].append(z);k='guided' if g else 'random';byseed[s][k]+=cost;byseed[s][k+'_proposals']+=proposals;byseed[s][k+'_steps']+=steps
    for i,x in enumerate(rows):
        runs=lookup[i];assert len(runs)==2*a.reps;b=min(r['cost'] for r in runs if not r['guided']);g=min(r['cost'] for r in runs if r['guided']);best=min(runs,key=lambda r:r['cost']);out.append(dict(id=i,family=x['family'],n=x['n'],before=x['after'],runs=runs));s=groups[x['family']];s['n']+=1;s['base']+=x['after'];s['normalized']+=runs[0]['normalized'];s['random']+=b;s['guided']+=g;s['portfolio']+=best['cost'];s['improved']+=best['cost']<x['after']
    summary=dict(config=vars(a),groups=dict(groups),seeds=dict(byseed),certificates_verified=len(rows)*(1+2*a.reps),coefficients_verified=sum(x['n']**3 for x in rows)*(1+2*a.reps),seconds=time.monotonic()-t)
    (root/'flip_results.json').write_text(json.dumps(out,separators=(',',':')));(root/'flip_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
