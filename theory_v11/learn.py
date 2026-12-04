"""CPU future-gain regression, same V10 proposal generator, frozen new test."""
import experiment as E
from experiment import *
from potential import potential,exact_checks
import numpy as np, pickle
from sklearn.ensemble import HistGradientBoostingRegressor
E.TRAIN=202612041101;E.TEST=202612041109
SEEDS=[202612041131,202612041132,202612041133]
OUT=P/'run'

def feat(c,d,n,dep,a,stats):
    before,p=potential(c,n);after,q=potential(d,n)
    stats['feature_calls']+=1;stats['feature_pair_upper_count']+=p+q
    return [*after,*[y-x for x,y in zip(before,after)],len(d)/n,len(c)-len(d),n,dep/4,float(a['op']=='subspace'),float(a['op']=='extract'),float(a['op']=='regroup')]

def make_training(rows,out):
    X=[];Y=[];stats=collections.Counter();rng=random.Random(E.TRAIN)
    for row in rows:
        c,n=unpack(row);seen={c}
        for dep in range(3):
            cs,st=opts(c,n,E.TRAIN+row['id']*10007+dep*1009,dep,seen);stats.update(st)
            aa=list({a.state:a for a in cs if a.legal and a.action!=STOP}.values())
            if not aa:break
            for a in aa:
                d=a.state;X.append(feat(c,d,n,dep,a.action,stats));u=d;vs=seen|{d}
                for j in range(2):
                    nxt,st=opts(u,n,rng.randrange(1<<32),min(dep+j+1,3),vs);stats.update(st);b=nxt[greedy(nxt)]
                    if b.action==STOP:break
                    u=b.state;vs.add(u)
                Y.append(len(d)-len(u))
            a=cs[greedy(cs)] if rng.random()<.75 else rng.choice(aa)
            if a.action==STOP:break
            c=a.state;seen.add(c)
        if (row['id']+1)%24==0:print('train',row['id']+1,len(X),flush=True)
    X=np.array(X);Y=np.array(Y);np.savez_compressed(out/'train_features.npz',X=X,y=Y)
    model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=12,l2_regularization=2,random_state=23).fit(X,Y)
    with (out/'value.pkl').open('wb') as f:pickle.dump(model,f)
    dump(out/'training.json',dict(samples=len(Y),features=X.shape[1],future_positive=int((Y>0).sum()),mean_future_gain=float(Y.mean()),train_mae=float(np.abs(model.predict(X)-Y).mean()),stats=stats,scope='Train labels: two bounded greedy future expansions, not optimal values.'))
    return model

def evaluate(row,method,seed,model):
    initial,n=unpack(row);best=initial;btrace=[];stats=collections.Counter();front=[(initial,0,[],0.)];seen={initial};t=time.perf_counter()
    for step in range(HORIZON):
        if not front:front=[(initial,0,[],0.)];seen={initial};stats['restarts']+=1
        front.sort(key=lambda z:(z[3],len(z[0]),-z[1],z[0]));c,dep,tr,_=front.pop(0)
        cs,st=opts(c,n,seed+step*1009,dep,seen);stats.update(st);stats['policy_calls']+=1
        legal=[a for a in cs if a.legal and a.action!=STOP];legal=list({a.state:a for a in reversed(legal)}.values())[::-1]
        scores={a.state:len(a.state) for a in legal}
        if method=='greedy':
            a=cs[greedy(cs)];legal=[] if a.action==STOP else [a]
        elif method=='teacher':legal=sorted(legal,key=lambda a:(len(a.state),a.state))[:2]
        elif method in ('learned','learned_beam','analytic_beam'):
            if legal:
                if step<HORIZON-1:
                    X=[feat(c,a.state,n,dep,a.action,stats) for a in legal]
                    pred=[max(x[2],x[14]) for x in X] if method=='analytic_beam' else np.maximum(0,model.predict(X))
                    scores={a.state:len(a.state)-.8*float(v) for a,v in zip(legal,pred)}
                legal=sorted(legal,key=lambda a:(scores[a.state],len(a.state),a.state))[:1 if method=='learned' else 2]
        else:raise ValueError(method)
        if not legal:stats['stop']+=1
        for a in legal:
            v=a.state;nt=tr+[dict(action=a.action,before=len(c),after=len(v))]
            if len(v)<len(best):best=v;btrace=nt
            seen.add(v)
            if dep+1<HORIZON:front.append((v,dep+1,nt,scores[v]))
        width=1 if method in ('greedy','learned') else 2
        front=sorted(front,key=lambda z:(z[3],len(z[0]),-z[1],z[0]))[:width]
    assert stats['proposal_slots']==96
    r=result(row,best,seed,stats,btrace,time.perf_counter()-t);r.update(feature_calls=stats['feature_calls'],feature_pair_upper_count=stats['feature_pair_upper_count']);return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=OUT);p.add_argument('--train',type=int,default=96);p.add_argument('--test',type=int,default=96);p.add_argument('--phase',choices=['train','eval'],required=True);p.add_argument('--seed',type=int,default=SEEDS[0]);args=p.parse_args();out=args.out
    if args.phase=='train':
        out.mkdir(parents=True,exist_ok=False);dump(out/'theory_checks.json',exact_checks());print('algebra checked',flush=True);sets=freeze(out,args.train,args.test);make_training(sets['train'],out);return
    assert args.seed in SEEDS
    assert sha(out/'eval.jsonl')==json.loads((out/'split_manifest.json').read_text())['splits']['eval']['sha256']
    rows=read(out/'eval.jsonl');model=pickle.loads((out/'value.pkl').read_bytes());seed=args.seed;res={};allrows={}
    for method in ['greedy','teacher','analytic_beam','learned','learned_beam']:
        potential.cache_clear();rr=[evaluate(r,method,seed+r['id']*10007,model) for r in rows];res[method]=summary(rr)|{k:sum(r.get(k,0) for r in rr) for k in ['feature_calls','feature_pair_upper_count']};allrows[method]=rr;jsonl(out/f'{method}_{seed}.jsonl',rr);print(seed,method,res[method]['final'],round(res[method]['search_seconds'],3),flush=True)
    base=allrows['teacher'];res['paired_vs_teacher']={k:dict(win=sum(a['final']<b['final'] for a,b in zip(v,base)),tie=sum(a['final']==b['final'] for a,b in zip(v,base)),loss=sum(a['final']>b['final'] for a,b in zip(v,base))) for k,v in allrows.items()};dump(out/f'receipt_{seed}.json',dict(seed=seed,methods=res))
if __name__=='__main__':main()
