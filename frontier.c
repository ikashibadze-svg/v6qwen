#include "propagate.c"
// Each vertex is enqueued once. A triangle can trigger only on its second event.
int frontier(const float *s,const int64_t *tri,int m,const int64_t *off,
             const int64_t *edges,int64_t *queue,int *stats){
  unsigned char active[2048]={0},hits[2048]={0};
  if(m>2048)return -1;
  int n=propagate(s,tri,m,0,queue,stats),head=0,rounds=0,visits=0,checks=0;
  double mean=0;
  for(int i=0;i<2048;i++)mean+=s[i];
  mean/=2048;
  for(int i=0;i<n;i++)active[queue[i]]=1;
  while(head<n){
    int stop=n;
    while(head<stop){
      int v=queue[head++];
      for(int i=off[v];i<off[v+1];i++){
        int j=edges[i];
        visits++;
        if(++hits[j]!=2)continue;
        checks++;
        for(int p=3*j;p<3*j+3;p++){
          int k=tri[p];
          if(!active[k] && s[k]>=mean){active[k]=1;queue[n++]=k;}
        }
      }
    }
    if(n>stop)rounds++;
  }
  stats[0]=rounds; stats[1]=visits; stats[2]=checks;
  return n;
}
