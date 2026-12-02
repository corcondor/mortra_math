"""Compile each certified bilinear tensor to an in-place CX/CCX accumulator.
Exact ANF checking is independent of the tensor-factor packer. Optional native
KickMix 1.0.0 verifies random/basis shots on actual emitted .kmx files.
"""
import argparse, json, random, hashlib, sys, tempfile
from pathlib import Path
from rank_drop import independent

def bits(x):
    return [i for i in range(x.bit_length()) if x>>i&1]

def compile_cert(cert,n):
    g=[]
    for a,b,c in cert:
        i,*aa=bits(a);j,*bb=bits(b);k,*cc=bits(c)
        # compute two input parities, conjugate output CCX by output shears
        pre=[('CX',p,i) for p in aa]+[('CX',n+p,n+j) for p in bb]+[('CX',2*n+k,2*n+p) for p in cc]
        g.extend(pre);g.append(('CCX',i,n+j,2*n+k));g.extend(reversed(pre))
    return g

def anf_check(g,n,T):
    # Polynomial over GF(2): a set of monomials, encoded by variable bitmasks.
    v=[{1<<i} for i in range(3*n)]
    for op,*q in g:
        if op=='CX':v[q[1]]^=v[q[0]]
        elif op=='CCX':
            p=set()
            for x in v[q[0]]:
                for y in v[q[1]]:p^={x|y}
            v[q[2]]^=p
        else:raise ValueError(op)
    assert all(v[i]=={1<<i} for i in range(2*n))
    for k in range(n):
        assert v[2*n+k]=={1<<(2*n+k)}|{(1<<i)|(1<<(n+j)) for i in range(n) for j in range(n) if (T[i][j]>>k)&1}, (n,k)
    return dict(cx=sum(x[0]=='CX' for x in g),ccx=sum(x[0]=='CCX' for x in g),width=3*n)

def kmx(g,n):
    r=[]
    for i,name in enumerate(('x','y','z')):
        r.append(f'REGISTER r{i} "{name}"')
        r.extend(f'APPEND_TO_REGISTER q{n*i+j} r{i}' for j in range(n))
    r.extend(op+' '+' '.join(f'q{i}' for i in q) for op,*q in g)
    return '\n'.join(r)+'\n'

def target(T,x,y):
    z=0
    for i in bits(x):
        for j in bits(y):z^=T[i][j]
    return z

def verify_native(p,T,n,seed,shots):
    import kickmix as km
    import numpy as np
    rng=random.Random(seed)
    states=[(1<<i,1<<j,0) for i in range(n) for j in range(n)]
    states += [(rng.randrange(1<<n),rng.randrange(1<<n),rng.randrange(1<<n)) for _ in range(shots)]
    c=km.Circuit.from_file(p,format='kmx');sim=km.Simulator(batch_size=len(states),seed=seed,debug_print=False,counting_operations=True);sim.use_same_registers_as(c)
    def qs(k):return km.array([km.q(k*n+i) for i in range(n)])
    def arr(k):return np.asarray([s[k] for s in states],dtype=np.uint64)
    for k in range(3):sim.write_across_shots(qs(k),((arr(k)[None,:]>>np.arange(n,dtype=np.uint64)[:,None])&1).astype(bool))
    sim.do(c)
    def read(k):return (sim.read_across_shots(qs(k)).astype(np.uint64)*(np.uint64(1)<<np.arange(n,dtype=np.uint64)[:,None])).sum(axis=0,dtype=np.uint64)
    assert np.array_equal(read(0),arr(0));assert np.array_equal(read(1),arr(1))
    assert np.array_equal(read(2),np.asarray([z^target(T,x,y) for x,y,z in states],dtype=np.uint64))
    assert not np.any(sim.read_phase_flipped_across_shots())
    return len(states)

def run(paths,native=False,shots=1024,seed=20261203,out='circuit_summary.json'):
    stats=dict(cases=0,circuits=0,width_max=0,teacher_ccx=0,new_ccx=0,teacher_cx=0,new_cx=0,native_shots=0,native=native,errors=0,kmx_hashes=[])
    with tempfile.TemporaryDirectory() as td:
        for path in paths:
            for row in json.loads(Path(path).read_text())['rows']:
                n=row['n'];T=independent(row['initial_certificate'],n);stats['cases']+=1
                for tag in ['teacher','new']:
                    cert=row['teacher_certificate'] if tag=='teacher' else row['certificate'];g=compile_cert(cert,n);m=anf_check(g,n,T)
                    stats['circuits']+=1;stats['width_max']=max(stats['width_max'],m['width']);stats[tag+'_ccx']+=m['ccx'];stats[tag+'_cx']+=m['cx']
                    s=kmx(g,n);p=Path(td)/'circuit.kmx';p.write_text(s);stats['kmx_hashes'].append(hashlib.sha256(s.encode()).hexdigest())
                    if native:stats['native_shots']+=verify_native(p,T,n,seed+stats['circuits'],shots)
    Path(out).write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps({k:v for k,v in stats.items() if k!='kmx_hashes'},indent=2))
    return stats
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--native',action='store_true');p.add_argument('--shots',type=int,default=1024);p.add_argument('--out',default='circuit_summary.json');run(**vars(p.parse_args()))
