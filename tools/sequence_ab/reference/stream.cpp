// End-time ordered streaming features. One pass for each held-out user fold.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Counts {
    int last=0, first=0, n=0, hit=0, engaged=0;
    float recent=0;
    void observe(const int* p) {
        if (!n) first=p[0];
        recent=1+recent*std::exp2((last-p[0])/1800.f);
        last=p[0]; ++n; hit+=p[3]; engaged+=p[5];
    }
    void write(int t,float* a) const {
        a[0]=std::log1p(n);
        a[1]=std::log1p(hit);
        a[2]=std::log1p(engaged);
        a[3]=(hit+.5f)/(n+2);
        a[4]=n?std::log1p(t-last):14.f;
        a[5]=n?std::log1p(t-first):14.f;
        a[6]=n?std::log1p(recent*std::exp2((last-t)/1800.f)):0;
    }
};
struct Item {
    Counts count[3];
    int marker=-1;
    float score[5]{};
    int taken=-1, seen=-1, read=-1;
};
extern "C" int build(int N,int n,int m,int width,const int* logs,const int* u,const int* t,
 const int* ptr,const int* seen,const int* hist,const int* ids,float* out,int8_t* flags,int folds) {
    for(int g=0;g<5;g++){
        std::vector<Item> data(N);
        int cursor=0;
        for(int i=0;i<n;++i) {
            if ((1000003LL*u[i]+31)%5!=g) continue;
            while(cursor<m && logs[8*cursor]+60<t[i]) {
                const int* e=logs+8*cursor++;
                if(e[6]!=g) data[e[2]].count[e[7]].observe(e);
            }
            for(int p=ptr[i];p<ptr[i+1];p++)data[seen[p]].seen=i;
            for(int p=0;p<20;p++)if(hist[i*20+p]>=0)data[hist[i*20+p]].read=i;
            const int* row=ids+i*width;
            for (int j=0;j<width;j++){
                auto &v=data[row[j]];
                if(v.marker!=i){v.marker=i;std::fill(v.score,v.score+5,0);}
                int lane=(width==300||j>=2700)?4:j>=2200?3:j>=1200?2:j>=200?1:0;
                int start[]={0,200,1200,2200,2700};
                int r=width==300?j:j-start[lane];
                if(!v.score[lane])v.score[lane]=1.f/std::log2(2.f+r);
            }
            for(int j=0;j<width;j++){
                auto &v=data[row[j]];
                int64_t z=static_cast<int64_t>(i)*width+j;
                flags[z]=v.taken==i||v.read==i?0:v.seen==i?2:1;
                v.taken=i;
                float* a=out+z*28;
                std::copy(v.score,v.score+5,a);
                a[5]=0;a[6]=0;
                for(auto x:v.score){a[5]+=x;a[6]+=(x>0);}
                for(int c=0;c<3;c++)v.count[c].write(t[i],a+7+7*c);
            }
        }
    }
    return 0;
}
