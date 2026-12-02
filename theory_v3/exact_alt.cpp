// Exact meet-in-the-middle search for tensor rank <= 5 in 3x3x3 over GF(2).
// GF(2): duplicate terms cancel, so only distinct terms need testing.
#include <array>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>
using namespace std;
struct Term {int a,b,c;uint32_t v;};
int main(){vector<Term> ts;for(int a=1;a<8;a++)for(int b=1;b<8;b++)for(int c=1;c<8;c++){uint32_t v=0;for(int i=0;i<3;i++)for(int j=0;j<3;j++)if((a>>i&1)&&(b>>j&1))v^=uint32_t(c)<<(3*(3*i+j));ts.push_back({a,b,c,v});}uint32_t t=0;int T[3][3]={{0,4,2},{4,0,1},{2,1,0}};for(int i=0;i<3;i++)for(int j=0;j<3;j++)t^=uint32_t(T[i][j])<<(3*(3*i+j));unordered_map<uint32_t,array<int,2>> pairs; pairs.reserve(60000);pairs[0]={-1,-1};for(int i=0;i<(int)ts.size();i++){pairs[ts[i].v]={i,-1};for(int j=i+1;j<(int)ts.size();j++)pairs[ts[i].v^ts[j].v]={i,j};}for(auto& p:pairs)if(pairs.count(t^p.first)){cerr<<"rank <=4 found\n";return 2;}cerr<<"rank <=4 excluded; pair syndromes "<<pairs.size()<<"\n";for(int i=0;i<(int)ts.size();i++)for(int j=i+1;j<(int)ts.size();j++)for(int k=j+1;k<(int)ts.size();k++){auto p=pairs.find(t^ts[i].v^ts[j].v^ts[k].v);if(p!=pairs.end()){cout<<"[";bool first=true;for(int x:{i,j,k,p->second[0],p->second[1]})if(x>=0){if(!first)cout<<",";first=false;auto z=ts[x];cout<<"["<<z.a<<","<<z.b<<","<<z.c<<"]";}cout<<"]\n";return 0;}}cerr<<"rank <=5 excluded\n";return 1;}
