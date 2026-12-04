"""CPU learned policy for composing GF(2)-linear block recipes. No LLM training."""
import argparse, json, time, random, hashlib, pathlib, itertools, collections
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from composition import *
from env import compile_frames, verify_circuit
P=pathlib.Path(__file__).parent
TRAIN_SEED=202612041307; TEST_SEED=202612041319
SEEDS=(202612041331,202612041332,202612041333)
SLOTS=24; ROUNDS=6

def make_split(count,train):
    rng=random.Random(TRAIN_SEED if train else TEST_SEED); out=[];seen=set()
    fams=('independent','shared','gauge_orbit') if train else ('independent','shared','gauge_orbit','projected','repeated_projection')
    for i in range(count):
        n=(6+i%3) if train else (9+i%3);b=(3+i%3) if train else (5+i%3);kind=fams[(i//3)%len(fams)]
        B=case(n,b,kind,rng.randrange(1<<63));T=target(B,n); key=(n,T)
        assert key not in seen;seen.add(key);out.append((n,kind,B,T))
    return out

class Problem:
    def __init__(self,row):
        self.n,self.family,self.blocks,self.target=row;self.b=len(self.blocks)
        self.menu=[tuple(local(b,k) for k in range(K)) for b in self.blocks]
        self.keys=[tuple(frozenset((a,b) for a,b,c in r) for r in m) for m in self.menu]
        self.possible=[frozenset.union(*m) for m in self.keys]
        self.other=[frozenset.union(*(v for j,v in enumerate(self.possible) if i!=j)) for i in range(self.b)]
        self.checks=0
    def cost(self,s):
        c=fuse(t for i,k in enumerate(s) for t in self.menu[i][k]);assert tensor(c,self.n)==self.target; self.checks+=1;return len(c),c
    def options(self,s,rng):
        # Same raw proposal generator for all policies; duplicates count against budget.
        # First 12 single updates; 12 joint updates. Each includes a basis and algorithm ID.
        for j in range(SLOTS):
            q=list(s);ii=rng.sample(range(self.b),1 if j<SLOTS//2 else 2)
            for i in ii:q[i]=rng.randrange(K)
            yield tuple(q),len(ii)
    def feature(self,s,c,old,arity,remaining):
        kk=[self.keys[i][k] for i,k in enumerate(s)]
        count=collections.Counter(t for keys in kk for t in keys)
        raw=sum(map(len,kk));potential=sum(len(v&self.other[i]) for i,v in enumerate(kk));pair=sum(len(a&b) for a,b in itertools.combinations(kk,2))
        return [len(c),len(c)/self.b,old-len(c),raw,raw-len(c),len(count)-len(c),pair,potential,potential/max(1,raw),sum(v>1 for v in count.values()),max(count.values(),default=0),len({a for a,b,z in c}),len({b for a,b,z in c}),sum(a.bit_count()+b.bit_count()+z.bit_count() for a,b,z in c)/max(1,len(c)),sum(META[k][0]=='strassen' for k in s),arity,remaining,self.b,self.n]
    def proposals(self,s,rng,seen):
        out=[]
        for q,arity in self.options(s,rng):
            if q in seen:continue
            cost,c=self.cost(q);out.append((q,cost,c,arity))
        return out

def greedy_step(p,s,rng):
    c,_=p.cost(s);out=p.proposals(s,rng,{s});best=min(out,key=lambda x:(x[1],x[0]),default=None)
    return best[0] if best and best[1]<c else s

def train(rows):
    X=[];Y=[];t=time.perf_counter();rng=random.Random(TRAIN_SEED+1);checks=0
    for i,row in enumerate(rows):
        p=Problem(row);s=(0,)*p.b
        for d in range(4):
            old,_=p.cost(s);opts=p.proposals(s,rng,{s});opts.sort(key=lambda x:(x[1],x[0]));sample=opts[:4]+rng.sample(opts[4:],min(4,len(opts[4:])))
            for q,cost,c,arity in sample:
                X.append(p.feature(q,c,old,arity,ROUNDS-d-1));v=q
                for _ in range(2):v=greedy_step(p,v,rng)
                val,_=p.cost(v);Y.append(cost-val)
            if not opts:break
            s=(opts[0] if rng.random()<.8 else rng.choice(opts))[0]
        checks+=p.checks
    X=np.array(X);Y=np.array(Y);m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=2,random_state=137).fit(X,Y)
    return m,dict(rows=len(rows),samples=len(Y),feature_count=X.shape[1],positive=int((Y>0).sum()),mean_target=float(Y.mean()),train_mae=float(np.abs(m.predict(X)-Y).mean()),checks=checks,seconds=time.perf_counter()-t)

def search(p,method,seed,model):
    rng=random.Random(seed);s=(0,)*p.b;initial,base=p.cost(s);best=(initial,s,base);front=[(initial,initial,s)];seen={s};trace=[];t=time.perf_counter();feature_calls=0;checked0=p.checks;accepted=collections.Counter()
    for step in range(ROUNDS):
        if not front:front=[(best[0],best[0],best[1])]
        _,old,s=front.pop(0);opts=p.proposals(s,rng,seen);ranked=[]
        if method=='single':opts=[o for o in opts if o[3]==1]
        for q,cost,c,arity in opts:
            if (cost,q)<(best[0],best[1]):best=(cost,q,c)
        if method=='learned' and opts and step<ROUNDS-1:
            F=[p.feature(q,c,old,arity,ROUNDS-step-1) for q,cost,c,arity in opts];feature_calls+=len(F);pred=np.maximum(0,model.predict(F))
        else:pred=[0.]*len(opts)
        for (q,cost,c,arity),v in zip(opts,pred):
            # Permit neutral/worsening steps for future value; best verified prefix retained.
            if method in ('greedy','single') and cost>=old:continue
            ranked.append((cost-.8*float(v),cost,q,arity))
        ranked.sort();width=2 if method=='beam' else 1
        if ranked:
            for score,cost,q,arity in ranked[:width]:
                seen.add(q);front.append((score,cost,q));accepted['joint' if arity==2 else 'single']+=1
                accepted['neutral_or_uphill']+=cost>=old
        front=sorted(front)[:width]
        trace.append(best[0])
    cost,state,c=best;assert tensor(c,p.n)==p.target
    return dict(initial=initial,final=cost,slots=ROUNDS*SLOTS,checked=p.checks-checked0,feature_calls=feature_calls,seconds=time.perf_counter()-t,trace=trace,**accepted),state,c

def main():
    import pickle
    t=time.perf_counter();trainrows=make_split(96,True);testrows=make_split(96,False); assert not ({(r[0],r[3]) for r in trainrows}&{(r[0],r[3]) for r in testrows})
    for name,rows in [('train',trainrows),('test',testrows)]: (P/f'{name}.json').write_text(json.dumps(rows,separators=(',',':')))
    m,tr=train(trainrows);(P/'value.pkl').write_bytes(pickle.dumps(m)); print('train',tr,flush=True)
    results={}; details=[];pre=0
    for seed in SEEDS:
        totals={};paired=collections.Counter()
        for i,row in enumerate(testrows):
            t0=time.perf_counter();p=Problem(row);pre+=time.perf_counter()-t0
            one={}
            for method in ('single','greedy','beam','learned'):
                rr,s,c=search(p,method,seed+i*1009,m);one[method]=rr;details.append(dict(seed=seed,id=i,family=row[1],method=method,state=s,certificate=c,**rr))
                tot=totals.setdefault(method,collections.Counter());tot.update({k:v for k,v in rr.items() if isinstance(v,(int,float))})
            for method in ('greedy','beam','learned'):
                d=one[method]['final']-one['greedy' if method!='greedy' else 'single']['final'];paired[method+(' win' if d<0 else ' tie' if d==0 else ' loss')]+=1
            if seed==SEEDS[0] and i%24==0:print('test',i,flush=True)
        results[str(seed)]={'methods':{k:dict(v) for k,v in totals.items()},'paired':dict(paired)};print(seed,{k:v['final'] for k,v in totals.items()},flush=True)
    # One final circuit for each test family x method, GF(4) using rank-three kernel.
    kernel=((1,1,3),(2,2,1),(3,3,2)) # x^2=x+1, derive output masks below
    def mul4(a,b):
        z=0
        for j in bits(b):z^=a<<j
        if z&4:z^=7
        return z
    target4=tuple(mul4(1<<i,1<<j) for i in range(2) for j in range(2))
    # m0 contributes to constant & x; m1 contributes constant only; m2 contributes x.
    assert tensor(kernel,2)==target4
    circuit_rows=[]
    for family in sorted({r[1] for r in testrows}):
        for method in ('single','greedy','beam','learned'):
            d=next(x for x in details if x['family']==family and x['method']==method);n,_,_,T=testrows[d['id']];c=field_expand(d['certificate'],kernel,2);tgt=field_target(T,n,2,mul4);assert tensor(c,2*n)==tgt;g,a=compile_frames(c,2*n);cost=verify_circuit(g,2*n,tgt);circuit_rows.append(dict(family=family,method=method,case=d['id'],**cost,gates=g,actions=a))
    report=dict(scope='CPU synthetic compositional block search. Equal raw proposal slots, not equal compute; all 63 local templates precomputed by all methods. Single ablation discards joint candidates.',recipes=K,train=tr,split=dict(train_seed=TRAIN_SEED,test_seed=TEST_SEED,train=96,test=96,train_dims=[6,7,8],test_dims=[9,10,11],heldout_families=['projected','repeated_projection'],sha256={name:hashlib.sha256((P/f'{name}.json').read_bytes()).hexdigest() for name in ('train','test')},exact_tensor_overlap=0),results=results,preprocessing_seconds=pre,circuits=len(circuit_rows),mismatches=0,seconds=time.perf_counter()-t)
    (P/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');(P/'rows.json').write_text(json.dumps(details,separators=(',',':')));(P/'circuits.json').write_text(json.dumps(circuit_rows,separators=(',',':')));print('done',report['seconds'],flush=True)
if __name__=='__main__':main()
