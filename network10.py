"""Triangle closure over shared 896-dimensional cone centers."""
from combined10 import Combined,name,prompts,AutoTokenizer,AutoModelForCausalLM
import torch,time,random,statistics,csv

def graph(c):
    d=torch.cdist(c,c)
    d.fill_diagonal_(torch.inf)
    # One triangle per center using its closest pair of neighbors.
    t=torch.cat([torch.arange(len(c))[:,None],d.topk(2,largest=False).indices],1)
    return torch.unique(t.sort(1).values,dim=0)

def seeds(s):
    # Coarse-to-fine mean splits until pairwise seed work fits a single vertex pass.
    a=torch.ones_like(s,dtype=torch.bool)
    while int(a.sum())**2>len(s):
        b=a & (s>=s[a].mean())
        if torch.equal(a,b) or not b.any():break
        a=b
    return a

def close(a,t,allowed):
    # Horn closure: any two active corners imply the third within the admissible set.
    rounds=0
    while True:
        fire=a[t].sum(1)>=2
        b=a.clone()
        b[t[fire].flatten()]=True
        b &= allowed
        if torch.equal(a,b):return a,rounds
        rounds+=1
        a=b

import ctypes as ct,subprocess,tempfile
def query(e,x,t,mode):
    assert x.shape==(896,) and x.dtype==torch.float32 and x.is_contiguous() and not x.is_cuda
    s=(e.centers@x)*e.norms
    order=torch.empty(2048,dtype=torch.long)
    rounds=ct.c_int()
    assert s.shape==(2048,) and s.is_contiguous() and t.is_contiguous() and t.dtype==torch.long
    n=e.propagate(s.data_ptr(),t.data_ptr(),len(t),mode,order.data_ptr(),ct.byref(rounds))
    order=order[:n]
    if mode==3:order=s.topk(n,sorted=False).indices.contiguous()
    rounds=rounds.value
    j=e.choose(len(order),order.data_ptr(),e.ptr[0].data_ptr(),e.ptr[1].data_ptr(),e.size.data_ptr(),x.data_ptr())
    return j,len(order),int(e.size[order].sum()),rounds

def bench(w,xs):
    assert xs.shape==(10,896)
    test=torch.tensor([[0,1,2],[1,2,3],[2,3,4]])
    a,r=close(torch.tensor([1,1,0,0,0],dtype=torch.bool),test,torch.ones(5,dtype=torch.bool))
    assert a.all() and r==3
    e=Combined(w)
    start=time.perf_counter()
    t=graph(e.centers)
    print('triangles',len(t),'shared vertices',int((t.flatten().bincount()>1).sum()),'setup',time.perf_counter()-start)
    t=t.contiguous()
    with tempfile.TemporaryDirectory() as tmp:
        path=tmp+'/p.so'
        subprocess.run(['gcc','-O3','-shared','-fPIC','propagate.c','-o',path],check=True)
        e.propagate=ct.CDLL(path).propagate
        e.propagate.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    for x in xs:
        s=(e.centers@x)*e.norms
        initial=seeds(s)
        for mode in range(3):
            a=initial
            if mode:
                while True:
                    b,_=close(a,t,initial|(s>=s.mean()))
                    if mode==2:b=b|(s>=s[b].min())
                    if torch.equal(a,b):break
                    a=b
            out=torch.empty(2048,dtype=torch.long)
            n=e.propagate(s.data_ptr(),t.data_ptr(),len(t),mode,out.data_ptr(),ct.byref(ct.c_int()))
            assert torch.equal(out[:n],torch.where(a)[0])
    methods={'full' :lambda x:(int((w@x).argmax()),2048,len(w),0),
             'fixed38':lambda x:(*e.fast(x,True)[:3],0),
             'seed':lambda x:query(e,x,t,0),
             'network':lambda x:query(e,x,t,1),'rank':lambda x:query(e,x,t,2),'budget':lambda x:query(e,x,t,3)}
    for f in methods.values():f(xs[0])
    rows=[]
    rng=random.Random(45)
    for rep in range(5):
        for i in rng.sample(range(10),10):
            x=xs[i]
            results={}
            for m in rng.sample(list(methods),len(methods)):
                start=time.perf_counter()
                res=methods[m](x)
                results[m]=(*res,1000*(time.perf_counter()-start))
            for m in methods:rows.append([rep,i,m,results['full'][0],*results[m]])
    with open('network10.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['rep','prompt','mode','reference','token','cones','rows','rounds','ms'])
        writer.writerows(rows)
    for m in methods:
        g=[r for r in rows if r[2]==m]
        print(m,sorted((r[1],r[5],r[7],r[3]==r[4]) for r in g if not r[0]),
              [statistics.mean(r[k] for r in g) for k in (5,6,7,8)],statistics.median(r[8] for r in g))
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    bench(model.lm_head.weight,xs)
