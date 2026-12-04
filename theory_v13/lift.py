"""Lift the local-minimum witness to the real GVQCC #620 GF(4096) kernel."""
import json,time,pathlib
from composition import tensor,field_expand,field_target
from env import compile_frames,verify_circuit
P=pathlib.Path(__file__).parent

def mul(a,b):
    z=0
    while b:
        if b&1:z^=a
        b>>=1;a<<=1
        if a&4096:a^=0x1053
    return z

def main():
    w=json.loads((P/'diagnostics.json').read_text())['trap'];v=json.loads((P/'v12_kernel.json').read_text());n=w['n'];N=12*n;T=field_target(w['target'],n,12,mul);rows=[];st=time.perf_counter()
    for state in ('before','after'):
        for key in ('initial_certificate','best_certificate'):
            c=field_expand(w['certificate_'+state],v[key],12);assert tensor(c,N)==T
            t=time.perf_counter();g,a=compile_frames(c,N);cost=verify_circuit(g,N,T);r=dict(state=state,kernel=key,scalar_products=len(w['certificate_'+state]),**cost,seconds=time.perf_counter()-t,gates=g,actions=a,certificate=c);rows.append(r);print({k:v for k,v in r.items() if k not in ('gates','actions','certificate')},flush=True)
    (P/'lift.json').write_text(json.dumps(dict(rows=rows,coefficient_comparisons=4*N**3,scope='Synthetic four-block composition using original and V12 transformed GVQCC #620 42-product GF(4096) kernel; not a DQI splice or paid estimate.',seconds=time.perf_counter()-st,mismatches=0),separators=(',',':')))
if __name__=='__main__':main()
