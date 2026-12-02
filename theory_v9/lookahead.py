"""Small CPU value model learns to rank exact witness actions at equal move-budget.
Training labels are bounded one-step lookahead. Test uses a new seed, dimensions 8-10.
No GPU or LLM training. Candidate enumeration is shared; exact verifier guards outputs.
"""
import argparse,random,json,time,collections,sys,hashlib
from pathlib import Path
from rank_drop import *
from program import case
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

def features(c,n):
    vals=[n,len(c),len(c)/n**2]
    for k in range(3):
        g=grouping(c,k,n);D=descriptors(g,n);rs=[z[4] for z in D];tot=sum(rs)
        vals += [len(g),len(g)/max(1,len(c)),tot/max(1,len(c)),max(rs,default=0),sum(x*x for x in rs)/max(1,tot),sum(x>1 for x in rs)/max(1,len(rs)),sum(t[k].bit_count() for t in c)/max(1,n*len(c))]
        # Pairwise common row/column spaces give exact feasibility information before testing pairings.
        ps=0;sumprod=0;largest=0;aligned=0
        for A,B in itertools.combinations(D,2):
            ca=len(A[2].keys()&B[2].keys())-1;cb=len(A[3].keys()&B[3].keys())-1
            if ca and cb:ps+=1;sumprod+=ca*cb;largest=max(largest,ca*cb)
            aligned+=A[0]^B[0] in g
        den=max(1,len(D)*(len(D)-1)/2)
        vals += [ps/den,sumprod/den,largest,aligned/den]
    return vals

def feats(c,d,n,a):
    return [len(c)-len(d),a.get('axis',0),len(a.get('us',[])),float(a['op']=='regroup')]+features(d,n)

def moves(c,n,seed):
    v,s=actions(c,n,seed,cap=8,pair_cap=256);seen=set();ret=[]
    for d,a in v:
        if d in seen or len(d)>=len(c):continue
        seen.add(d);ret.append((d,a))
    return ret

def newcase(i,dims,rng,samples):
    fam=['random','latent_rank','field','cyclic','truncated'];n=dims[i%len(dims)];f=fam[(i//len(dims))%len(fam)];t=case(n,f,rng,rng.randrange(1<<32),samples);return n,f,t

def train(count,seed):
    r=random.Random(seed);X=[];Y=[];groups=0;start=time.monotonic();cache={}
    for i in range(count):
        n,f,t=newcase(i,[4,5,6,7],r,8);c,_=chart(t['initial'],n)
        for step in range(3):
            ds=moves(c,n,seed+i*1009+step)
            if not ds:break
            for j,(d,a) in enumerate(ds):
                nxt=moves(d,n,seed+i*1009+step+1)
                gain=len(d)-(len(nxt[0][0]) if nxt else len(d));X.append(feats(c,d,n,a));Y.append(gain)
            groups+=1;c=ds[0][0]
        if (i+1)%40==0:print('train',i+1,'groups',groups,'labels',len(Y),flush=True)
    m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=2,random_state=seed%2**32).fit(np.array(X),np.array(Y))
    return m,dict(problems=count,groups=groups,labels=len(Y),seed=seed,train_mae=float(mean_absolute_error(Y,m.predict(X))),seconds=time.monotonic()-start)

def solve(c,n,seed,mode,model=None,rounds=4):
    c,frame=chart(c,n);start=time.monotonic();rng=random.Random(seed);calls=0;choices=[]
    for k in range(rounds):
        ds=moves(c,n,seed+k*1009);calls+=1
        if not ds:break
        if mode=='greedy':i=0
        elif mode=='random':i=rng.randrange(len(ds))
        elif mode=='learned':
            pred=model.predict(np.array([feats(c,d,n,a) for d,a in ds]));i=min(range(len(ds)),key=lambda j:(len(ds[j][0])-max(0,pred[j]),len(ds[j][0]),j))
        elif mode=='lookahead':
            future=[]
            for d,a in ds:
                z=moves(d,n,seed+(k+1)*1009);calls+=1;future.append(len(z[0][0]) if z else len(d))
            i=min(range(len(ds)),key=lambda j:(future[j],len(ds[j][0]),j))
        d,a=ds[i];choices.append([i,len(ds),len(c),len(d)]);c=d
    return unchart(c,frame),dict(calls=calls,seconds=time.monotonic()-start,choices=choices)

def evaluate(count,seed,train_count,output):
    model,training=train(train_count,seed+1);r=random.Random(seed);rows=[];start=time.monotonic();modes=['greedy','random','learned','lookahead']
    for i in range(count):
        n,f,t=newcase(i,[8,9,10],r,32);c=t['initial'];T=independent(c,n);q={'id':i,'n':n,'family':f,'initial':len(c),'old_teacher':t['teacher_cost'],'target_sha256':hashlib.sha256(str(cert_pack(c,n)).encode()).hexdigest(),'results':{}}
        for k in modes:
            d,s=solve(c,n,seed+10007*i,k,model);assert independent(d,n)==T; q['results'][k]=dict(cost=len(d),certificate=d,**s)
        rows.append(q)
        if (i+1)%12==0:print('test',i+1,{k:sum(x['results'][k]['cost'] for x in rows) for k in modes},flush=True)
    totals={k:{'cost':sum(x['results'][k]['cost'] for x in rows),'calls':sum(x['results'][k]['calls'] for x in rows),'seconds':sum(x['results'][k]['seconds'] for x in rows)} for k in modes}
    summary=dict(train=training,test_n=count,test_seed=seed,dims=[8,9,10],initial=sum(x['initial'] for x in rows),teacher=sum(x['old_teacher'] for x in rows),totals=totals,learned_beats_greedy=sum(x['results']['learned']['cost']<x['results']['greedy']['cost'] for x in rows),learned_ties_greedy=sum(x['results']['learned']['cost']==x['results']['greedy']['cost'] for x in rows),learned_loses_greedy=sum(x['results']['learned']['cost']>x['results']['greedy']['cost'] for x in rows),verified_certificates=len(rows)*len(modes),coefficients_verified=len(modes)*sum(x['n']**3 for x in rows),seconds=time.monotonic()-start)
    Path(output).write_text(json.dumps(dict(summary=summary,rows=rows),separators=(',',':')));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=60);p.add_argument('--seed',type=int,default=202612030523);p.add_argument('--train-count',type=int,default=160);p.add_argument('--output',default='theory_v9/lookahead_results.json');evaluate(**vars(p.parse_args()))
