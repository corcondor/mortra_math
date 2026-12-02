// Rank-raising bridge for isolated flip-graph vertices.
#define main flip_main
#include "flip.cpp"
#undef main
Cert bridge(const Cert& v,int i,int j,int k,bool o){
    if(i>j)swap(i,j);auto a=v[i],b=v[j];int p=(k+1)%3,q=(k+2)%3;if(o)swap(p,q);
    T t=a,u=a,w=b;t[k]^=b[k];u[k]=b[k];u[q]^=b[q];w[p]^=a[p];
    Cert out=v;out.erase(out.begin()+j);out.erase(out.begin()+i);insert_term(out,t);insert_term(out,u);insert_term(out,w);return out;
}
Result search_bridge(Cert initial,uint64_t seed,int budget){mt19937_64 rng(seed);Result r;r.best=initial;Cert cur=initial;auto ms=moves(cur);int stalled=0;
    while(r.proposals<budget&&cur.size()>=2){if(stalled>=128){cur=r.best;ms=moves(cur);stalled=0;}
        Cert next;bool jump=ms.empty()||(cur.size()==r.best.size()&&rng()%16==0);
        if(jump){int i=rng()%cur.size(),j=rng()%(cur.size()-1);if(j>=i)++j;next=bridge(cur,i,j,rng()%3,rng()&1);}else{auto m=ms[rng()%ms.size()];next=flip(cur,m,rng()&1);}
        ++r.proposals;++stalled;
        if(next.size()>r.best.size()+1)continue;
        ++r.accepted;if(next.size()<r.best.size()){r.best=next;++r.improvements;stalled=0;}cur=move(next);ms=moves(cur);
    }return r;
}
int main(int argc,char**argv){int budget=argc>1?stoi(argv[1]):2048,reps=argc>2?stoi(argv[2]):2,ncase;cin>>ncase;for(int id=0;id<ncase;++id){int n,r;cin>>n>>r;Cert c(r);for(auto& t:c)cin>>t[0]>>t[1]>>t[2];Cert norm;for(auto t:c)insert_term(norm,t);for(int s=0;s<reps;++s){auto a=search_bridge(norm,20261260ULL+10007ULL*id+s,budget);cout<<id<<' '<<s<<' '<<a.best.size()<<' '<<a.proposals<<' '<<a.accepted<<' '<<a.improvements;for(auto t:a.best)cout<<' '<<t[0]<<' '<<t[1]<<' '<<t[2];cout<<'\n';}}return 0;}
