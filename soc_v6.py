"""CPU top-1 experiment. Run with Python 3.12, torch 2.7.1 CPU, transformers 4.48.3."""
import ast, ctypes, hashlib, json, math, pathlib, random, statistics, subprocess, tempfile, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Store the vocabulary in binary16, accumulate in FP32 without expanding the matrix.
KERNEL = r"""
#include <immintrin.h>
void scan(const unsigned short *w, const float *x, float *out, int rows) {
    for (int i=0; i<rows; ++i,w+=768) {
        __m512 a=_mm512_setzero_ps(), b=a, c=a, d=a;
        for (int k=0; k<768; k+=64) {
#define STEP(acc,j) acc=_mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w+k+j))),_mm512_loadu_ps(x+k+j),acc)
            STEP(a,0); STEP(b,16); STEP(c,32); STEP(d,48);
#undef STEP
        }
        out[i]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a,b),_mm512_add_ps(c,d)));
    }
}
"""

class SOC:
    def __init__(self, W):
        assert W.shape==(50257,768) and W.dtype==torch.float32 and not W.is_cuda
        self.W=W
        self.fn=None
        if 'AVX512' in torch.backends.cpu.get_cpu_capability():
            with tempfile.TemporaryDirectory() as folder:
                path=folder+'/scan.so'
                subprocess.run(['gcc','-O3','-mavx512f','-mfma','-shared','-fPIC','-x','c','-','-o',path],
                               input=KERNEL,text=True,check=True)
                self.fn=ctypes.CDLL(path).scan
                self.fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]
                self.fn.restype=None
        self.half=W.half().contiguous()
        # Rowwise Cauchy bound + conservative FP32 summation allowance for both paths.
        errors=[]
        for w,h in zip(W.split(1024),self.half.split(1024)):
            u,v=w.double(),h.double()
            errors.append((u-v).norm(dim=1)+1e-4*(u.norm(dim=1)+v.norm(dim=1)))
        self.err=torch.cat(errors).float()

    def scores(self,x):
        assert x.shape==(768,) and x.is_contiguous() and x.dtype==torch.float32 and not x.is_cuda
        if self.fn is None:
            return self.half.float()@x
        z=x.new_empty(len(self.W))
        self.fn(self.half.data_ptr(),x.data_ptr(),z.data_ptr(),len(z))
        return z

    def select(self,x):
        z=self.scores(x)
        radius=self.err*x.norm()+1e-4
        ids=torch.where(z+radius>=(z-radius).max())[0]
        exact=self.W.index_select(0,ids)@x
        if len(ids)>1:
            best,idx=exact.topk(2)
            # If the short GEMV could alter the order, repeat the reference operation.
            if best[0]-best[1] <= 2*radius[ids].max():
                return int((self.W@x).argmax()),len(ids),True
        return int(ids[exact.argmax()]),len(ids),False

    def witness(self,x,prev):
        # Empirical only. Check the gap and its change along 7 rival directions.
        z=self.scores(x)
        values,ids=z.topk(8)
        if values[0]-values[1]<4:
            return None
        w=self.W.index_select(0,ids)
        axes=w[:1]-w[1:]
        gap=axes@x
        step=axes@(x-prev)
        if torch.all(gap>=4) and torch.all(gap-step>0) and torch.all(gap>2*step.abs()):
            return int(ids[0])
        return None

def forward(model,soc,ids,mode):
    tr=model.transformer
    h=tr.drop(tr.wte(ids)+tr.wpe(torch.arange(ids.size(1))[None]))
    for depth,block in enumerate(tr.h,1):
        h=block(h,use_cache=False)[0]
        if mode=='early' and depth==8:
            prev=tr.ln_f(h[0,-1])
        if mode=='early' and depth==9:
            x=tr.ln_f(h[0,-1])
            # Geometric gate in normalized residual space.
            if torch.dot(prev,x)>.90*prev.norm()*x.norm():
                j=soc.witness(x,prev)
                if j is not None:
                    return j,depth,0,False
    x=tr.ln_f(h[0,-1])
    if mode=='full':
        return int(model.lm_head(x).argmax()),depth,0,False
    j,n,fallback=soc.select(x)
    return j,depth,n,fallback

def prompts():
    tree=ast.parse(pathlib.Path('gemini-code-1797901747204.py').read_text())
    original=next(ast.literal_eval(a.value) for a in ast.walk(tree) if isinstance(a,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id=='prompts' for t in a.targets))
    return original+EXTRA.strip().splitlines()

EXTRA="""
The quick brown fox jumps over the lazy
The United States of
New York City is located in the state of
The capital of Japan is
The capital of Germany is
The Eiffel Tower is in
He was born in the year
There are seven days in a
There are twelve months in a
The chemical symbol for gold is
The speed of light in a vacuum is
The square root of 81 is
The answer to life, the universe and everything is
One, two, three, four,
Monday, Tuesday, Wednesday,
January, February, March,
Red, green, and
North, south, east and
The sun rises in the
A journey of a thousand miles begins with a single
To be or not to
All that glitters is not
Once upon a time there was a
In the middle of the night I heard
She opened the door and saw
If I had known that yesterday, I would have
The most important part of the story was
When the storm passed, the children
What happens if we
Why is the sky
I would like to thank you for
Please let me know if you have any
Could you explain the difference between
In conclusion, these results
According to the latest report, the company
By the end of the quarter, sales had
The stock market closed on Friday with a
Despite the evidence, the jury
The study found no significant difference between
Our hypothesis is that the
The results are shown in Figure
In a randomized controlled trial, participants were
The function returns the sum of
def factorial(n):
for i in range(
import numpy as
from collections import
SELECT * FROM users WHERE
console.log("Hello
The HTTP status code for not found is
The file could not be opened because
A binary tree has a left and a
In order to install this package, run
git commit -m "
The word for water in Spanish is
Bonjour, comment allez
La capitale de la France est
Столица Грузии
თბილისი არის
The cat sat on the
The dog chased the
After a long day at work, I
I never said that he
It is not clear whether
The train arrived at the station at
The little girl asked her mother to
He picked up his phone and
At the edge of the forest stood a
The only thing we have to fear is
The first rule of Fight Club is
Harry Potter and the Philosopher's
The Lord of the
Barack Obama was the 44th President of the United
The currency of the United Kingdom is the
London is the capital of the United
A triangle has three
An apple a day keeps the
The opposite of up is
Two plus two equals
1, 2, 3, 4, 5,
10 + 10 =
0 1 0 1 0 1 0
abc abc abc abc
hello hello hello hello
Thank you very
Best regards,
This page was last edited on
All rights
Read more about
For more information, please visit
"""

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained('gpt2')
    model=AutoModelForCausalLM.from_pretrained('gpt2',use_safetensors=True).eval()
    qs=prompts()
    xs=[tok(q,return_tensors='pt').input_ids for q in qs]
    start=time.perf_counter()
    soc=SOC(model.lm_head.weight)
    print('N, index seconds, extra bytes, AVX512',len(qs),time.perf_counter()-start,
          soc.half.numel()*2+soc.err.numel()*4,bool(soc.fn),flush=True)
    refs=[int(model(x,use_cache=False).logits[0,-1].argmax()) for x in xs]
    modes=['full','soc','early']
    rng=random.Random(2026)
    rows=[]
    for name in modes:
        for x in xs[:3]:forward(model,soc,x,name)
    for rep in range(3):
        order=list(range(len(xs)))
        rng.shuffle(order)
        for i in order:
            rng.shuffle(modes)
            for name in modes:
                start=time.perf_counter()
                j,d,n,f=forward(model,soc,xs[i],name)
                ms=(time.perf_counter()-start)*1000
                rows.append(dict(i=i,rep=rep,mode=name,ms=ms,depth=d,id=j,ref=refs[i],size=n,fallback=f))
        print('round',rep+1,flush=True)
    pathlib.Path('measurements.json').write_text(json.dumps(rows))
    for lo,hi in [(0,10),(10,len(xs)),(0,len(xs))]:
        for mode in ['full','soc','early']:
            group=[r for r in rows if r['mode']==mode and lo<=r['i']<hi]
            first=[r for r in group if not r['rep']]
            print(lo,hi,mode,'mismatches', [r['i'] for r in first if r['id']!=r['ref']],
                  'exits',sum(r['depth']<12 for r in first),'fallback',sum(r['fallback'] for r in first),
                  'median,mean ms',*[round(fn(r['ms'] for r in group),3) for fn in [statistics.median,statistics.mean]])
    assert all(r['id']==r['ref'] for r in rows if r['mode']!='early')
if __name__=='__main__':
    main()
