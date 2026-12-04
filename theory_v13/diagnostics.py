"""Additional post-hoc controls and exact local-minimum witness, without retraining."""
import search as S
from search import *
import pickle

class SingleProblem(Problem):
    def options(self,s,rng):
        for _ in range(SLOTS):
            q=list(s);q[rng.randrange(self.b)]=rng.randrange(K);yield tuple(q),1

def local_trap(row):
    p=Problem(row);s=(0,)*p.b;cost,c=p.cost(s);singles=0;steps=0
    while True:
        best=(cost,s,c)
        for i in range(p.b):
            for k in range(K):
                if k==s[i]:continue
                q=s[:i]+(k,)+s[i+1:];v,d=p.cost(q);singles+=1
                if v<best[0]:best=(v,q,d)
        if best[0]==cost:break
        cost,s,c=best;steps+=1
    joint_checks=0
    for i,j in combinations(range(p.b),2):
        for a,b in product(range(K),repeat=2):
            if a==s[i] or b==s[j]:continue
            q=list(s);q[i]=a;q[j]=b;q=tuple(q);v,d=p.cost(q);joint_checks+=1
            if v<cost:
                c1=list(s);c1[i]=a;c2=list(s);c2[j]=b
                v1,_=p.cost(tuple(c1));v2,_=p.cost(tuple(c2))
                return dict(family=row[1],n=p.n,blocks=p.blocks,target=p.target,local_minimum=cost,after=v,state=s,new_state=q,changed=[i,j],single_costs=[v1,v2],single_neighbors_at_min=p.b*(K-1),single_checks_total=singles,joint_checks=joint_checks,descent_steps=steps,certificate_before=c,certificate_after=d)
    return None

def main():
    start=time.perf_counter();m=pickle.loads((P/'value.pkl').read_bytes());rows=make_split(96,False);assert json.loads((P/'test.json').read_text())==json.loads(json.dumps(rows))
    ctrl={}
    for seed in SEEDS:
        totals={}
        for i,row in enumerate(rows):
            for method in ['single_full','walk','greedy_double']:
                S.ROUNDS=12 if method=='greedy_double' else 6
                p=SingleProblem(row) if method=='single_full' else Problem(row)
                r,_,_=search(p,'greedy' if method!='walk' else 'walk',seed+i*1009,m)
                t=totals.setdefault(method,collections.Counter());t.update({k:v for k,v in r.items() if isinstance(v,(int,float))})
        ctrl[str(seed)]={k:dict(v) for k,v in totals.items()};print('controls',seed,{k:v['final'] for k,v in totals.items()},flush=True)
    S.ROUNDS=6
    # Separate diagnostic seed, not the headline test. Full single-neighbor exhaustion.
    trap=None
    for i in range(12):
        n=6+i%2;row=(n,'gauge_orbit',case(n,4,'gauge_orbit',202612041701+i),None);row=row[:3]+(target(row[2],n),)
        trap=local_trap(row)
        if trap:trap['seed']=202612041701+i;break
    print('trap',None if trap is None else {k:v for k,v in trap.items() if k not in ('blocks','target','certificate_before','certificate_after')},flush=True)
    res=dict(scope='Post-hoc additional controls after first benchmark, no refit. Double greedy has twice slots, approximate runtime comparison only.',controls=ctrl,trap=trap,seconds=time.perf_counter()-start)
    (P/'diagnostics.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':
    from itertools import combinations
    main()
