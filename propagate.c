#include <stdint.h>
#include <math.h>
int propagate(const float *s,const int64_t *tri,int m,int mode,int64_t *out,int *rounds){
  unsigned char active[2048],next[2048];
  double mean=0,total=0;
  for(int i=0;i<2048;i++){active[i]=1;mean+=s[i];}
  int n=2048;
  total=mean; mean/=2048;
  while(n*n>2048){
    double cut=total/n;
    int prev=n;
    for(int i=0;i<2048;i++)if(active[i] && s[i]<cut){active[i]=0;total-=s[i];n--;}
    if(n==prev)break;
  }
  *rounds=0;
  while(mode){
    float floor=INFINITY;
    for(int i=0;i<2048;i++)next[i]=active[i];
    for(int j=0;j<3*m;j+=3){
      if(active[tri[j]]+active[tri[j+1]]+active[tri[j+2]]>=2)
        for(int k=j;k<j+3;k++)if(s[tri[k]]>=mean)next[tri[k]]=1;
    }
    for(int i=0;i<2048;i++)if(next[i] && s[i]<floor)floor=s[i];
    int changed=0;
    for(int i=0;i<2048;i++)if(!active[i] && (next[i] || (mode==2 && s[i]>=floor))){
      active[i]=1;changed++;
    }
    if(!changed)break;
    ++*rounds;
  }
  n=0;
  for(int i=0;i<2048;i++)if(active[i])out[n++]=i;
  return n;
}
