// Independent bit-parallel verification of the synthesized 36-wire accumulator.
// Every x,y pair (2^24) is checked; z has mixed bit patterns. Exact symbolic
// verification in parity_walk.py additionally covers all arbitrary z.
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>
#include <cstdlib>
struct Gate{int op,a,b,c;};
int main(){int ng;std::cin>>ng;std::vector<Gate> g(ng);for(auto &e:g){std::cin>>e.op>>e.a>>e.b>>e.c;}
 std::array<uint64_t,6> lo{};for(int j=0;j<6;++j)for(int i=0;i<64;++i)if(i>>j&1)lo[j]|=1ULL<<i;
 constexpr uint64_t ones=~0ULL;uint64_t checked=0;
 for(int x=0;x<4096;++x)for(int h=0;h<64;++h){std::array<uint64_t,36> q{},init{};for(int i=0;i<12;++i){q[i]=(x>>i&1)?ones:0;q[i+12]=i<6?lo[i]:((h>>(i-6)&1)?ones:0);q[i+24]=lo[(i+2)%6]^((x>>(i%12)&1)?ones:0);}init=q;
  for(auto e:g){if(e.op==0)q[e.b]^=q[e.a];else q[e.c]^=q[e.a]&q[e.b];}
  std::array<uint64_t,23> prod{};for(int i=0;i<12;++i)if(x>>i&1)for(int j=0;j<12;++j)prod[i+j]^=init[12+j];
  // x^12+x^6+x^4+x+1, 0x1053.
  for(int k=22;k>=12;--k)for(int j:{0,1,4,6})prod[k-12+j]^=prod[k];
  for(int i=0;i<24;++i)if(q[i]!=init[i]){std::cerr<<"input mismatch\n";return 1;}
  for(int i=0;i<12;++i)if(q[i+24]!=(init[i+24]^prod[i])){std::cerr<<"output mismatch\n";return 2;}checked+=64;
 }
 std::cout<<"{\"pairs_checked\":"<<checked<<",\"mismatches\":0}\n";
}
