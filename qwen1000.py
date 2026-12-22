import csv,random,json,torch,time,hashlib,statistics,sys
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(2)
torch.set_grad_enabled(False)
name="Qwen/Qwen2.5-0.5B"
def inputs(model):
    tok=AutoTokenizer.from_pretrained(name)
    tok.pad_token=tok.eos_token
    data=open(sys.argv[1],'rb').read()
    print('dataset SHA256',hashlib.sha256(data).hexdigest())
    qs=sorted({r['instruction'].strip() for r in json.loads(data) if not r['input'].strip()})
    random.Random(12345).shuffle(qs)
    qs=qs[:1000]
    assert len(set(qs))==1000
    ids=tok(qs).input_ids
    assert len(set(map(tuple,ids)))==1000
    order=sorted(range(1000),key=lambda i:len(ids[i]))
    xs=torch.empty(1000,896)
    for k in range(0,1000,16):
        idx=order[k:k+16]
        batch=tok([qs[i] for i in idx],padding=True,return_tensors='pt')
        h=model.model(**batch,use_cache=False).last_hidden_state
        xs[idx]=h[torch.arange(len(idx)),batch.attention_mask.sum(1)-1]
        if k%160==0:print('states',k)
    return xs

import ctypes,subprocess,tempfile
from soc_v6 import KERNEL
from refined import Refined
class Dynamic(Refined):
    def __init__(self,W):
        assert W.shape==(151936,896) and W.dtype==torch.float32 and not W.is_cuda
        self.W=W
        assert "AVX512" in torch.backends.cpu.get_cpu_capability()
        kernel=KERNEL.replace('768','896').replace('unsigned short','signed char').replace(
            '_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(w+k+j)))',
            '_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w+k+j))))')
        assert 'cvtph' not in kernel
        with tempfile.TemporaryDirectory() as folder:
            path=folder+'/screen.so'
            subprocess.run(['gcc','-O3','-mavx512f','-mfma','-shared','-fPIC','-x','c','-','-o',path],
                           input=kernel,text=True,check=True)
            self.fn=ctypes.CDLL(path).scan
            self.fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]
            self.fn.restype=None
        self.q=torch.empty(W.shape,dtype=torch.int8)
        self.scale=W.abs().amax(dim=1).clamp_min(1e-20)/127
        self.err=torch.empty(len(W))
        for k in range(0,len(W),2048):
            sl=slice(k,k+2048)
            w=W[sl]
            s=self.scale[sl,None]
            self.q[sl]=(w/s).round().clamp(-127,127).char()
            v=self.q[sl].double()*s.double()
            self.err[sl]=(w.double()-v).norm(dim=1)+1.2e-4*(w.double().norm(dim=1)+v.norm(dim=1))
    def scores(self,x):
        assert x.shape==(896,) and x.is_contiguous() and x.dtype==torch.float32 and not x.is_cuda
        z=x.new_empty(len(self.W))
        self.fn(self.q.data_ptr(),x.data_ptr(),z.data_ptr(),len(z))
        return z*self.scale

def bench(W,xs):
    t=time.perf_counter()
    soc=Dynamic(W)
    print('setup',time.perf_counter()-t)
    for x in xs[:5]:
        assert soc.select(x)[0]==int((W@x).argmax())
    rng=random.Random(102)
    rows=[]
    for i,x in enumerate(xs):
        times={}
        order=['full','dynamic']
        rng.shuffle(order)
        for mode in order:
            start=time.perf_counter()
            if mode=='full':ref=int((W@x).argmax())
            else:j,n,f=soc.select(x)
            times[mode]=(time.perf_counter()-start)*1000
        rows.append([i,ref,j,n,int(f),round(times['full'],4),round(times['dynamic'],4)])
        if i%100==99:print(i+1, sum(r[1]!=r[2] for r in rows),statistics.mean(r[3] for r in rows),flush=True)
    with open('qwen1000.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['id','ref','soc','candidates','fallback','full_ms','dynamic_ms'])
        w.writerows(rows)
    print('matches',sum(r[1]==r[2] for r in rows),'fallback',sum(r[4] for r in rows))
    for col in [3,5,6]:
        a=sorted(r[col] for r in rows)
        print(col,'mean median p95 min max',statistics.mean(a),statistics.median(a),a[949],a[0],a[-1])
    assert all(r[1]==r[2] for r in rows)

if __name__=='__main__':
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,use_safetensors=True).eval()
    bench(model.lm_head.weight,inputs(model))
