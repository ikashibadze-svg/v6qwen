"""Reconstructed spherical IVF experiment for exactly ten distinct prompts."""
import torch, time, random, csv
from torch.nn.functional import normalize
from transformers import AutoTokenizer, AutoModelForCausalLM
from soc_v6 import prompts

def build(w):
    torch.manual_seed(42)
    u=normalize(w)
    c=u[torch.randperm(len(w))[:256]]
    for _ in range(12):
        labels=(u@c.T).argmax(1)
        c=normalize(torch.zeros_like(c).index_add_(0,labels,u))
    ids=[torch.where(labels==i)[0] for i in range(256)]
    blocks=[w[a] for a in ids]
    return c,ids,blocks,torch.stack([b.norm(dim=1).max() for b in blocks])

def bench(w,xs):
    assert xs.shape==(10,896)
    t=time.perf_counter()
    c,ids,blocks,norms=build(w)
    print('index seconds',time.perf_counter()-t)
    def run(x,m):
        if m==0:return int((w@x).argmax()),256,len(w),0.
        order=((c@x)*norms).topk(64).indices.tolist()
        start=0
        scores=[]
        for k in ([8,32,64] if m==1.5 else [8,16,32,64]):
            for j in order[start:k]:scores.append(blocks[j]@x)
            z=torch.cat(scores)
            v,idx=z.topk(2)
            gap=float(v[0]-v[1])
            if gap>=m or k==64:
                pos=int(idx[0])
                for j in order[:k]:
                    if pos<len(ids[j]):return int(ids[j][pos]),k,len(z),gap
                    pos-=len(ids[j])
            start=k
    rng=random.Random(12)
    methods=[0,.5,.8,1.,1.5]
    for m in methods:run(xs[0],m)
    rows=[]
    for i,x in enumerate(xs):
        order=methods.copy()
        rng.shuffle(order)
        vals={}
        for m in order:
            t=time.perf_counter()
            j,k,n,d=run(x,m)
            vals[m]=(j,k,n,d,1000*(time.perf_counter()-t))
        for m in methods:rows.append([i,m,vals[0][0],*vals[m]])
    with open('adaptive10.csv','w') as f:
        wr=csv.writer(f)
        wr.writerow(['prompt','threshold_0_is_full','ref','token','k','candidates','gap','ms'])
        wr.writerows(rows)
    for m in methods:
        g=[r for r in rows if r[1]==m]
        print(m,'misses',[r[0] for r in g if r[2]!=r[3]],'mean ms',sum(r[-1] for r in g)/10,'k',[r[4] for r in g],'sizes',[r[5] for r in g])
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    path='Qwen/Qwen2.5-0.5B'
    tok=AutoTokenizer.from_pretrained(path)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    bench(model.lm_head.weight,xs)
