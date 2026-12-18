#include <algorithm>
#include <cmath>
#include <vector>
#include <unordered_set>
#include <cstdint>
using Key=uint64_t;
extern "C" void replay(int n,int size,const int *user,const int *ts,const int *ids,
 const float *score,const int *topic,const int *sub,float spread,float variety,
 float repeat,int protect,int *out){
  std::vector<int> count(size);
  std::unordered_set<Key> delivered;
  auto key=[&](int i,int v){return Key(user[i])*size+v;};
  // Commit only after all requests sharing the timestamp have been scored.
  for(int start=0,end=0;start<n;start=end){
    while(end<n && ts[end]==ts[start])++end;
    for(int i=start;i<end;++i){
      const int *cand=ids+100*i;
      int *target=out+10*i;
      if(cand[0]<0){std::copy_n(cand,10,target);continue;}
      float base[100];
      int nt[44]={},ns[312]={};
      for(int j=0;j<100;++j){
        int v=cand[j],k=count[v];
        float exposure=k?0.65f+0.35f*std::log1p(float(k)):0.f;
        base[j]=score[100*i+j]-spread*exposure-repeat*delivered.count(key(i,v));
      }
      for(int r=0;r<10;++r){
        int best=r;
        if(r>=protect){
          float mx=-1e30f;
          for(int j=0;j<100;++j){
            int v=cand[j];
            float val=base[j]-variety*(0.45f*std::min(nt[topic[v]],3)+0.90f*std::min(ns[sub[v]],2));
            if(val>mx){mx=val;best=j;}
          }
        }
        int v=target[r]=cand[best]; ++nt[topic[v]]; ++ns[sub[v]];
        base[best]=-1e35f;
      }
    }
    for(int i=start;i<end;++i)for(int j=0;j<10;++j){
      int v=out[10*i+j];
      if(v>=0){++count[v];delivered.insert(key(i,v));}
    }
  }
}
