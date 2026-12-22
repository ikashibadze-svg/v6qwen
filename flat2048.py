import torch,time,random,statistics,csv,hashlib,pathlib,os
from torch.nn.functional import normalize
from soc_v6 import prompts
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(2)
torch.set_grad_enabled(False)
name='Qwen/Qwen2.5-0.5B'
def build(w):
    u=normalize(w)
    c=u[torch.randperm(len(w),generator=torch.Generator().manual_seed(42))[:2048]]
    for step in range(12):
        a=torch.cat([(part@c.T).argmax(1) for part in u.split(8192)])
        c=normalize(torch.zeros_like(c).index_add_(0,a,u))
        print(step+1,flush=True)
    ids=a.argsort(stable=True)
    counts=a.bincount(minlength=len(c))
    norms=torch.zeros(len(c)).scatter_reduce_(0,a,w.norm(dim=1),reduce='amax')
    return c,ids,counts,norms
def index(w):
    t=time.perf_counter()
    key=hashlib.sha256(memoryview(w.contiguous().numpy())).hexdigest()
    path=pathlib.Path('flat2048-v1-'+key+'.pt')
    if not path.exists():
        data=build(w)
        tmp=path.with_suffix('.tmp')
        torch.save(data,tmp)
        os.replace(tmp,path)
        print('build+save',time.perf_counter()-t,path.stat().st_size,flush=True)
    t=time.perf_counter()
    c,ids,counts,norms=torch.load(path,weights_only=True)
    packed=w[ids]
    print('reload+pack',time.perf_counter()-t,flush=True)
    return c,ids.split(counts.tolist()),packed.split(counts.tolist()),norms

def bench(w,xs,ind):
    c,ids,blocks,norms=ind
    assert xs.shape==(10,896)
    def order(x,kind):
        scores=c@x
        if kind=='scaled':scores*=norms
        return scores
    def run(x,kind,m):
        if kind=='full':return int((w@x).argmax()),2048,len(w)
        probe=order(x,kind).topk(64).indices.tolist()
        scores=[]
        prev=0
        for k in ([38] if m==-1 else [64] if m==-2 else [4,8,16,32,64]):
            scores.extend(blocks[j]@x for j in probe[prev:k])
            prev=k
            z=torch.cat(scores)
            if z.numel()<2:continue
            vals,idx=z.topk(2)
            if k==64 or float(vals[0]-vals[1])>=m:
                p=int(idx[0])
                for j in probe[:k]:
                    if p<len(ids[j]):return int(ids[j][p]),k,len(z)
                    p-=len(ids[j])
        raise RuntimeError('no candidates')
    methods=[('full',0)]+[(kind,m) for kind in ['cos','scaled'] for m in [-1,-2,.5,.8,1.,1.5]]
    refs=[int((w@x).argmax()) for x in xs]
    for kind in ['cos','scaled']:
        ranks=[]
        for ref,x in zip(refs,xs):
            seq=order(x,kind).argsort(descending=True).tolist()
            rank=next(i+1 for i,j in enumerate(seq) if (ids[j]==ref).any())
            ranks.append((rank,sum(len(ids[j]) for j in seq[:rank])))
        print(kind,ranks)
    for kind,m in methods:run(xs[0],kind,m)
    rng=random.Random(42)
    rows=[]
    for rep in range(5):
        for i in rng.sample(range(10),10):
            for kind,m in rng.sample(methods,len(methods)):
                t=time.perf_counter()
                token,k,n=run(xs[i],kind,m)
                ms=1000*(time.perf_counter()-t)
                rows.append([i,rep,kind,m,refs[i],token,k,n,round(ms,5)])
    with open('flat2048.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['prompt','rep','kind','margin_minus1_fixed38_minus2_fixed64','ref','id','k','rows','ms'])
        writer.writerows(rows)
    for kind,m in methods:
        g=[r for r in rows if r[2:4]==[kind,m]]
        print(kind,m,'misses',sorted(set(r[0] for r in g if r[4]!=r[5])),*[round(statistics.mean(r[j] for r in g),4) for j in [6,7,8]])
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    w=model.lm_head.weight
    bench(w,xs,index(w))
