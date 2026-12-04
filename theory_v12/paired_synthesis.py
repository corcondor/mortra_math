"""Paired moving-frame restarts for two exact GF(4096) certificates."""
import json,pathlib,time
from quotient_bridge import MASKS,refit,TARGET,N,compile_frames,verify_circuit
def main():
    r=json.loads(pathlib.Path('quotient_results.json').read_text());certs={'original':refit(MASKS),'quotient':tuple(map(tuple,r['best_certificate']))};out={};seeds=list(range(202612041300,202612041556));start=time.perf_counter()
    for name,c in certs.items():
        costs=[];best=None;st=time.perf_counter()
        for s in seeds:
            g,a=compile_frames(c,N,s,randomized=True);cost=verify_circuit(g,N,TARGET);costs.append(cost['cx'])
            if best is None or cost['cx']<best['cx']:best=dict(**cost,seed=s,gates=g,actions=a)
        g,a=compile_frames(c,N);cost=verify_circuit(g,N,TARGET)
        if cost['cx']<best['cx']:best=dict(**cost,seed=None,gates=g,actions=a)
        out[name]=dict(restarts=len(seeds)+1,deterministic_cx=cost['cx'],randomized_mean_cx=sum(costs)/len(costs),best=best,seconds=time.perf_counter()-st,costs=costs)
    res=dict(seeds=seeds,results=out,seconds=time.perf_counter()-start,scope='Identical synthesis restart budget for original and selected certificate. Selection of quotient certificate additionally used 32 graph expansions; not end-to-end matched compute.')
    pathlib.Path('paired_synthesis.json').write_text(json.dumps(res,indent=2)+'\n');print({k:{j:v for j,v in x.items() if j not in ('costs','best')}|{'best':{j:v for j,v in x['best'].items() if j not in ('gates','actions')}} for k,x in out.items()})
if __name__=='__main__':main()
