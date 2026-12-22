"""Flat SOC with empirical or bounded stopping. No fixed logit margin."""
from flat2048 import index,name,prompts,AutoTokenizer,AutoModelForCausalLM
from qwen1000 import Dynamic
from witness10 import Witness
import torch,statistics,time,csv,random,ctypes,tempfile,subprocess
KERNEL=r"""
#include <immintrin.h>
#include <float.h>
int choose(int count,const long *list,const float **weights,const long **ids,const long *sizes,const float *x){
  float best=-FLT_MAX;
  int token=-1;
  for(int t=0;t<count;t++){
    long c=list[t];
    const float *w=weights[c];
    for(long r=0;r<sizes[c];r++,w+=896){
      __m512 a=_mm512_setzero_ps(),b=a,d=a,e=a;
      for(int k=0;k<896;k+=64){
#define ACC(v,j) v=_mm512_fmadd_ps(_mm512_loadu_ps(w+k+j),_mm512_loadu_ps(x+k+j),v)
        ACC(a,0);ACC(b,16);ACC(d,32);ACC(e,48);
#undef ACC
      }
      float z=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a,b),_mm512_add_ps(d,e)));
      if(z>best){best=z;token=ids[c][r];}
    }
  }
  return token;
}
"""

class Combined(Witness):
    def __init__(self,w):
        self.centers,self.ids,self.blocks,self.norms=index(w)
        self.labels=torch.empty(len(w),dtype=torch.long)
        for i,ids in enumerate(self.ids):self.labels[ids]=i
        self.screen=Dynamic(w)
        self.ptr=[torch.tensor([v.data_ptr() for v in arrays],dtype=torch.long) for arrays in (self.blocks,self.ids)]
        self.size=torch.tensor([len(v) for v in self.ids])
        with tempfile.TemporaryDirectory() as tmp:
            path=tmp+'/choose.so'
            subprocess.run(['gcc','-O3','-mavx512f','-mfma','-shared','-fPIC','-x','c','-','-o',path],input=KERNEL,text=True,check=True)
            self.choose=ctypes.CDLL(path).choose
            self.choose.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5
            self.choose.restype=ctypes.c_int
    def fast(self,x,fixed=False):
        scores=(self.centers@x)*self.norms
        if fixed:
            order=scores.topk(38).indices
        else:
            # Empirical witness. Estimate frontier from the current distribution.
            sd,mean=torch.std_mean(scores)
            frontier=mean+2*sd
            order=torch.where(scores>=frontier)[0]
            if not len(order):order=scores.argmax().view(1)
        assert x.shape==(896,) and x.dtype==torch.float32 and x.is_contiguous() and not x.is_cuda
        order=order.contiguous()
        j=self.choose(len(order),order.data_ptr(),self.ptr[0].data_ptr(),self.ptr[1].data_ptr(),self.size.data_ptr(),x.data_ptr())
        return j,len(order),int(self.size[order].sum()),False

def bench(w,xs):
    assert xs.shape==(10,896)
    t=time.perf_counter()
    e=Combined(w)
    print('setup',time.perf_counter()-t)
    methods={'full':lambda x:(int((w@x).argmax()),2048,len(w),False),
             'fixed38':lambda x:e.fast(x,True),'empirical':e.fast,'bounded':e.decide}
    for fn in methods.values():fn(xs[0])
    rng=random.Random(36)
    rows=[]
    for rep in range(5):
        for i in rng.sample(range(10),10):
            x=xs[i]
            out={}
            for m in rng.sample(list(methods),len(methods)):
                t=time.perf_counter()
                ans=methods[m](x)
                out[m]=(*ans,1000*(time.perf_counter()-t))
            for m in methods:rows.append([i,rep,m,out['full'][0],*out[m]])
    with open('combined10.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['prompt','rep','method','ref','id','cones','fp_rows','retry','ms'])
        writer.writerows(rows)
    for m in methods:
        g=[r for r in rows if r[2]==m]
        print(m,sorted(set(r[0] for r in g if r[3]!=r[4])),[statistics.mean(r[k] for r in g) for k in [5,6,7,8]],statistics.median(r[8] for r in g))
    assert all(r[3]==r[4] for r in rows if r[2]=='bounded')

if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    bench(model.lm_head.weight,xs)
