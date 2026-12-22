"""CON triangles: query point and adjacent scaled cone centers in the query direction."""
from combined10 import Combined, name, prompts, AutoTokenizer, AutoModelForCausalLM
import torch,time,random,statistics,csv

def boundary(v,idx,dist):
    # Triangle with query point x and scaled centers a,b.
    # Difference of squared distances corrected for unequal center norms,
    # divided by twice the base length, equals x projected onto (a-b)/|a-b|.
    gaps=v[:-1]-v[1:]
    valid=(v[:-1]>=v.mean()) & (gaps>0)
    if not valid.any():return len(v)
    if dist is not None:
        gaps=gaps/dist[idx[:-1],idx[1:]].clamp_min(torch.finfo(v.dtype).eps)
    g=gaps[valid]
    merit=(g-g.mean()).cumsum(0)
    return int(valid.nonzero()[merit.argmax(),0])+1

def query(e,x,dist):
    assert x.is_contiguous() and x.shape==(896,) and x.dtype==torch.float32 and not x.is_cuda
    v,idx=((e.centers@x)*e.norms).sort(descending=True)
    order=idx[:boundary(v,idx,dist)].contiguous()
    j=e.choose(len(order),order.data_ptr(),e.ptr[0].data_ptr(),e.ptr[1].data_ptr(),e.size.data_ptr(),x.data_ptr())
    return j,len(order),int(e.size[order].sum())

def bench(w,xs):
    assert xs.shape==(10,896)
    assert boundary(torch.ones(7),torch.arange(7),None)==7
    assert boundary(torch.tensor([4.,4.,1.,0.]),torch.arange(4),None)==2
    e=Combined(w)
    start=time.perf_counter()
    a=e.centers*e.norms[:,None]
    dist=torch.cdist(a,a)
    print('distance setup seconds',time.perf_counter()-start)
    for x in xs:
        v,idx=(a@x).sort(descending=True)
        u,b=a[idx[:-1]].double(),a[idx[1:]].double()
        rhs=((x-b).square().sum(1)-(x-u).square().sum(1)+u.square().sum(1)-b.square().sum(1))/2
        assert torch.allclose(rhs,(u-b)@x.double(),atol=1e-8)
        assert torch.allclose(dist[idx[:-1],idx[1:]].double(),(u-b).norm(dim=1),atol=1e-5)
    methods={'full':lambda x:(int((w@x).argmax()),2048,len(w)),
             'fixed38':lambda x:e.fast(x,True)[:3],
             'triangle':lambda x:query(e,x,dist),
             'cumulative':lambda x:query(e,x,None)}
    for fn in methods.values():fn(xs[0])
    rng=random.Random(45)
    rows=[]
    for rep in range(5):
        for i in rng.sample(range(10),10):
            x=xs[i]
            results={}
            for m in rng.sample(list(methods),len(methods)):
                t=time.perf_counter()
                result=methods[m](x)
                results[m]=(*result,1000*(time.perf_counter()-t))
            for m in methods:rows.append([rep,i,m,results['full'][0],*results[m]])
    with open('triangle10.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['rep','prompt','mode','ref','token','cones','rows','ms'])
        writer.writerows(rows)
    for m in methods:
        g=[r for r in rows if r[2]==m]
        print(m,sorted((r[1],r[5],r[3]==r[4]) for r in g if not r[0]),
              [statistics.mean(r[k] for r in g) for k in (5,6,7)],statistics.median(r[7] for r in g))
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    bench(model.lm_head.weight,xs)
