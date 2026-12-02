#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
using T=array<uint32_t,3>; using Cert=vector<T>;
void insert_term(Cert& v,T t){while(t[0]&&t[1]&&t[2]){bool merged=false;for(size_t i=0;i<v.size();++i){int m=0,k=0;for(int j=0;j<3;++j){if(v[i][j]==t[j])++m;else k=j;}if(m>=2){if(m==3){v.erase(v.begin()+i);return;}t[k]^=v[i][k];v.erase(v.begin()+i);merged=true;break;}}if(!merged){v.push_back(t);return;}}}
struct Move{int i,j,k;};
vector<Move> moves(const Cert& v){vector<Move> r;for(int i=0;i<(int)v.size();++i)for(int j=i+1;j<(int)v.size();++j)for(int k=0;k<3;++k)if(v[i][k]==v[j][k])r.push_back({i,j,k});return r;}
pair<T,T> replacement(const Cert& v,Move m,bool o){auto a=v[m.i],b=v[m.j];int p=(m.k+1)%3,q=(m.k+2)%3;if(o)swap(p,q);a[q]^=b[q];b[p]^=a[p];return {a,b};}
Cert flip(const Cert& v,Move m,bool o){auto [a,b]=replacement(v,m,o);Cert out=v;out.erase(out.begin()+m.j);out.erase(out.begin()+m.i);insert_term(out,a);insert_term(out,b);return out;}
int witness(const Cert& v,Move m,bool o){auto [a,b]=replacement(v,m,o);int ans=0;for(int l=0;l<(int)v.size();++l)if(l!=m.i&&l!=m.j){int x=0,y=0;for(int k=0;k<3;++k){x+=a[k]==v[l][k];y+=b[k]==v[l][k];}ans+=x>=2;ans+=y>=2;}return ans;}
struct Result{Cert best;int proposals=0,accepted=0,improvements=0;};
Result search(Cert initial,uint64_t seed,int budget,bool guided){mt19937_64 rng(seed);Result r;r.best=initial;Cert cur=initial;auto ms=moves(cur);int stalled=0;while(r.proposals<budget&&!ms.empty()){if(stalled>=128){cur=r.best;ms=moves(cur);stalled=0;if(ms.empty())break;}Move chosen{};bool o=false;int best_w=-1;int batch=guided?min(8,budget-r.proposals):1;for(int k=0;k<batch;++k){auto m=ms[rng()%ms.size()];bool b=rng()&1;int score=guided?witness(cur,m,b):0;++r.proposals;if(score>best_w){chosen=m;o=b;best_w=score;}}auto next=flip(cur,chosen,o);++r.accepted;if(next.size()<r.best.size()){r.best=next;++r.improvements;stalled=0;}else ++stalled;cur=move(next);ms=moves(cur);}return r;}
int main(int argc,char**argv){int budget=argc>1?stoi(argv[1]):1024,reps=argc>2?stoi(argv[2]):3,ncase;cin>>ncase;for(int id=0;id<ncase;++id){int n,r;cin>>n>>r;Cert c(r);for(auto& t:c)cin>>t[0]>>t[1]>>t[2];Cert norm;for(auto t:c)insert_term(norm,t);for(int s=0;s<reps;++s)for(int g=0;g<2;++g){auto a=search(norm,20261260ULL+10007ULL*id+s,budget,g);cout<<id<<' '<<s<<' '<<g<<' '<<norm.size()<<' '<<a.best.size()<<' '<<a.proposals<<' '<<a.accepted<<' '<<a.improvements;for(auto t:a.best)cout<<' '<<t[0]<<' '<<t[1]<<' '<<t[2];cout<<'\n';}}return 0;}
