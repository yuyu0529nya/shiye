// Each row is scored before observing any event available at that second.
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <unordered_map>
#include <vector>

struct Stat {
    int viewed=0, click=0, latest=0;
    float hot=0, positive=0;
    void add(int t,int y){
        float decay = std::exp2((latest-t)/1800.f);
        hot=hot*decay+1; positive=positive*decay+y;
        ++viewed; click+=y; latest=t;
    }
    void write(float *&out,int t) const {
        float decay=std::exp2((latest-t)/1800.f);
        *out++=viewed; *out++=click; *out++=(click+.75f)/(viewed+3);
        *out++=viewed?t-latest:100000; *out++=hot*decay;
        *out++=(positive*decay+.75f)/(hot*decay+3);
    }
};
struct User {
    Stat overall;
    std::unordered_map<int,Stat> type,topic,sub;
    std::deque<int> clicked,skipped;
    void add(int t,int v,int y,const float *m){
        overall.add(t,y); type[m[0]].add(t,y); topic[m[1]].add(t,y); sub[m[2]].add(t,y);
        auto &q=y?clicked:skipped;
        q.push_front(v);
        if(q.size()>24)q.pop_back();
    }
};
extern "C" int make(int catalog,int rows,int nlog,int width,const int *events,const int *users,
    const int *ts,const int *history,const int *ptr,const int *ids,const float *meta,
    const float *vec,float *dest) {
    std::vector<Stat> articles(catalog);
    std::unordered_map<int,User> members;
    int cur=0;
    for(int i=0;i<rows;++i){
        const int t=ts[i];
        while(cur<nlog && events[4*cur]<t){
            const int *e=events+4*cur++;
            articles[e[2]].add(e[0],e[3]);
            members[e[1]].add(e[0],e[2],e[3],meta+8*e[2]);
        }
        auto &u=members[users[i]];
        const int *hist=history+20*i;
        for(int j=ptr[i];j<ptr[i+1];++j){
            const int id=ids[j];
            const float *m=meta+8*id;
            float *f=dest+(long long)j*width;
            for(int k=0;k<8;++k)*f++=m[k];
            for(auto stat:{articles[id],u.overall,u.type[m[0]],u.topic[m[1]],u.sub[m[2]]})
                stat.write(f,t);
            const float *z=vec+192*id;
            for(int group=0;group<3;++group){
                const auto &q=group==1?u.clicked:u.skipped;
                int n=group?q.size():20;
                float total=0, same[3]={}, peak[3]={}, avg[3]={}, first[3]={},last=0;
                for(int k=0;k<n;++k){
                    const int v=group?q[k]:hist[k];
                    if(v<0 || v==id)continue;
                    const float *a=vec+192*v;
                    float tx=0,im=0;
                    #pragma omp simd reduction(+:tx)
                    for(int b=0;b<128;++b)tx+=a[b]*z[b];
                    #pragma omp simd reduction(+:im)
                    for(int b=128;b<192;++b)im+=a[b]*z[b];
                    float sims[3]={tx,im,tx+im};
                    float w=1.f/(1.f+.18f*k);
                    for(int b=0;b<3;++b){
                        peak[b]=std::max(peak[b],sims[b]);
                        avg[b]+=sims[b]*w;
                        if(k<4) first[b]=std::max(first[b],sims[b]);
                        same[b]+=w*(meta[v*8+b]==m[b]);
                    }
                    if(k==0)last=tx+im;
                    total+=w;
                }
                *f++=total; *f++=last;
                for(int b=0;b<3;++b){
                    *f++=peak[b];*f++=first[b];*f++=avg[b]/std::max(total,.001f);
                    *f++=same[b]/std::max(total,.001f);
                }
            }
            if(f-dest!=(long long)(j+1)*width)return 1;
        }
    }
    return 0;
}
