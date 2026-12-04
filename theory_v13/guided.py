"""V13b: common-support-indexed action generation and exact interaction identity."""
from search import *
import search as S
import pickle
from itertools import combinations
SEED=202612041907

class Guided(Problem):
    def __init__(self,row):
        super().__init__(row);self.post=[];self.sig=[]
        for kk in self.keys:
            p=defaultdict(list);s=defaultdict(list)
            for i,k in enumerate(kk):
                s[tuple(sorted(k))].append(i)
                for t in sorted(k):p[t].append(i)
            self.post.append(p);self.sig.append(s)
        self.common={(i,j):(tuple(sorted(self.possible[i]&self.possible[j])),tuple(sorted(self.sig[i].keys()&self.sig[j].keys()))) for i,j in combinations(range(self.b),2)}
    def options(self,s,rng):
        active=[self.keys[i][k] for i,k in enumerate(s)]
        for t in range(SLOTS):
            q=list(s);i=rng.randrange(self.b)
            if t<SLOTS//2:
                avail=tuple(sorted(self.possible[i]&frozenset.union(*(v for j,v in enumerate(active) if i!=j))))
                q[i]=rng.choice(self.post[i][rng.choice(avail)]) if avail and t%3 else rng.randrange(K)
                yield tuple(q),1
            else:
                j=rng.choice([j for j in range(self.b) if i!=j]);i,j=sorted((i,j));common,sig=self.common[i,j]
                if sig and t%3==1:
                    u=rng.choice(sig);q[i]=rng.choice(self.sig[i][u]);q[j]=rng.choice(self.sig[j][u])
                elif common and t%3:
                    u=rng.choice(common);q[i]=rng.choice(self.post[i][u]);q[j]=rng.choice(self.post[j][u])
                else:q[i],q[j]=rng.randrange(K),rng.randrange(K)
                yield tuple(q),2

def fresh():
    r=random.Random(SEED);out=[];seen=set();families=('independent','shared','gauge_orbit','projected','repeated_projection')
    for i in range(96):
        n=9+i%3;b=5+i%3;f=families[(i//3)%len(families)];B=case(n,b,f,r.randrange(1<<63));T=target(B,n);key=n,T;assert key not in seen;seen.add(key);out.append((n,f,B,T))
    return out

def interaction_checks(rows):
    rng=random.Random(SEED+1);N=0;max_interaction=0;max_shared=0;negative=positive=0
    def masks(c):return {(a,b):z for a,b,z in c}
    for row in rows:
        p=Problem(row)
        for _ in range(40):
            s=tuple(rng.randrange(K) for _ in range(p.b));i,j=rng.sample(range(p.b),2);a,b=rng.randrange(K),rng.randrange(K)
            u=list(s);u[i]=a;v=list(s);v[j]=b;w=list(u);w[j]=b
            c0,c1,c2,c12=[p.cost(q)[0] for q in (s,u,v,w)]
            z=masks(cert(p.blocks,s));old1=masks(p.menu[i][s[i]]);new1=masks(p.menu[i][a]);old2=masks(p.menu[j][s[j]]);new2=masks(p.menu[j][b])
            d1={k:old1.get(k,0)^new1.get(k,0) for k in old1.keys()|new1.keys()};d2={k:old2.get(k,0)^new2.get(k,0) for k in old2.keys()|new2.keys()}
            inter={k for k in d1.keys()&d2.keys() if d1[k] and d2[k]};eta=sum(bool(z.get(k,0)^d1[k]^d2[k])-bool(z.get(k,0)^d1[k])-bool(z.get(k,0)^d2[k])+bool(z.get(k,0)) for k in inter)
            assert eta==c12-c1-c2+c0 and abs(eta)<=2*len(inter)
            negative+=eta<0;positive+=eta>0;N+=1;max_interaction=max(max_interaction,abs(eta));max_shared=max(max_shared,len(inter))
    return dict(checks=N,negative=negative,positive=positive,max_abs_interaction=max_interaction,max_shared_keys=max_shared,mismatches=0)

def main():
    t=time.perf_counter();rows=fresh();prior=make_split(96,False)+make_split(96,True);assert not ({(r[0],r[3]) for r in rows}&{(r[0],r[3]) for r in prior});(P/'fresh_test.json').write_text(json.dumps(rows,separators=(',',':')));m=pickle.loads((P/'value.pkl').read_bytes());out={};pre=collections.Counter()
    for seed in SEEDS:
        totals={}
        for i,row in enumerate(rows):
            for name,klass,method in [('random_greedy',Problem,'greedy'),('random_beam',Problem,'beam'),('random_learned',Problem,'learned'),('guided_greedy',Guided,'greedy'),('guided_beam',Guided,'beam'),('guided_learned',Guided,'learned'),('double_random',Problem,'greedy')]:
                t0=time.perf_counter();p=klass(row);pre[name]+=time.perf_counter()-t0;S.ROUNDS=12 if name=='double_random' else 6
                r,_,_=search(p,method,seed+i*1009,m);totals.setdefault(name,collections.Counter()).update({k:v for k,v in r.items() if isinstance(v,(int,float))})
        out[str(seed)]={k:dict(v) for k,v in totals.items()};print(seed,{k:v['final'] for k,v in totals.items()},flush=True)
    checks=interaction_checks(rows);print(checks,flush=True);(P/'guided_receipt.json').write_text(json.dumps(dict(scope='Fresh split after V13 design; no new fitting. All methods use same preexisting model where applicable. Preprocessing separately timed; raw slots matched except double_random.',seed=SEED,sha256=hashlib.sha256((P/'fresh_test.json').read_bytes()).hexdigest(),n=96,exact_tensor_overlap_with_v13_train_test=0,results=out,preprocessing_seconds=pre,interaction=checks,seconds=time.perf_counter()-t),indent=2)+'\n')
if __name__=='__main__':main()
