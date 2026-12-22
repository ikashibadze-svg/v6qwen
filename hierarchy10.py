"""Query-independent two-level SOC bounds, then exact or screened resolution."""
from adaptive10 import build,prompts
from qwen1000 import Dynamic,name
from transformers import AutoTokenizer,AutoModelForCausalLM
import torch,time,random,csv,statistics

class Level:
    def __init__(self,groups):
        self.sizes=torch.tensor([len(g) for g in groups])
        self.center=torch.stack([g.mean(0) for g in groups])
        self.radius=torch.stack([(g-c).norm(dim=1).max() for g,c in zip(groups,self.center)])
        self.mn=torch.stack([g.amin(0) for g in groups])
        self.mx=torch.stack([g.amax(0) for g in groups])
        self.rep=torch.stack([g[(g-c).norm(dim=1).argmin()] for g,c in zip(groups,self.center)])
    def bounds(self,x):
        # Split the largest hidden coordinates from the residual ball.
        idx=x.abs().topk(16).indices
        v=x[idx]
        residual=x.clone()
        residual[idx]=0
        box=self.mx[:,idx]@v.clamp_min(0)+self.mn[:,idx]@v.clamp_max(0)
        bound=torch.minimum(self.center@x+self.radius*x.norm(),
                            self.center@residual+self.radius*residual.norm()+box)
        return bound+.001*x.norm()

class Tree:
    def __init__(self,W):
        self.W=W
        _,ids,blocks,_=build(W)
        self.root=Level(blocks)
        leaves=[]
        self.parent=[]
        for i,(idx,b) in enumerate(zip(ids,blocks)):
            # Norm buckets within each angular cluster.
            parts=idx[b.norm(dim=1).argsort()].split(16)
            leaves.extend(parts)
            self.parent.extend([i]*len(parts))
        self.parent=torch.tensor(self.parent)
        self.ids=torch.cat(leaves)
        self.child=Level([W[a] for a in leaves])
        self.screen=Dynamic(W)
    def filter(self,x):
        floor=(self.root.rep@x).max()-.001*x.norm()
        upper=self.root.bounds(x)
        roots=upper>=floor
        # Vectorized evaluation over the complete metadata table, never per-token weights.
        child=self.child.bounds(x)
        keep=roots[self.parent] & (child>=floor)
        return roots,keep,upper,child
    def run(self,x,compressed):
        roots,keep,_,_=self.filter(x)
        k=int(roots.sum())
        n=int(keep.sum())
        if bool(keep.all()):
            if compressed:
                j,count,fb=self.screen.select(x)
                return j,k,n,len(self.W),int(fb)
            return int((self.W@x).argmax()),k,n,len(self.W),1
        selected=self.ids[keep.repeat_interleave(self.child.sizes)]
        vals=self.W[selected]@x
        j=int(vals.argmax())
        if len(vals)>1 and vals.topk(2).values.diff().abs().item()<=.002*x.norm():
            return int((self.W@x).argmax()),k,n,len(self.W),1
        return int(selected[j]),k,n,len(selected),0

def bench(w,xs):
    assert xs.shape==(10,896)
    t=time.perf_counter()
    tree=Tree(w)
    print('setup',time.perf_counter()-t,'leaves',len(tree.parent),flush=True)
    for x in xs:
        a,b,u,v=tree.filter(x)
        true=torch.segment_reduce((w@x)[tree.ids],'max',lengths=tree.child.sizes)
        assert (true<=v).all() and (true<=u[tree.parent]).all()
    methods=['full','tree','hybrid','screen']
    def run(m,x):
        if m=='full':return int((w@x).argmax()),0,0,len(w),0
        if m=='screen':
            j,count,fb=tree.screen.select(x)
            return j,0,0,len(w),int(fb)
        return tree.run(x,m=='hybrid')
    for m in methods:run(m,xs[0])
    rng=random.Random(45)
    rows=[]
    for rep in range(5):
        for i in rng.sample(range(10),10):
            x=xs[i]
            results={}
            for m in rng.sample(methods,len(methods)):
                start=time.perf_counter()
                result=run(m,x)
                results[m]=(*result,1000*(time.perf_counter()-start))
            for m in methods:rows.append([i,rep,m,results['full'][0],*results[m]])
    with open('hierarchy10.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['prompt','rep','mode','reference','token','cones_remaining','leaves_remaining','token_rows','full_retry_or_fallback','ms'])
        writer.writerows(rows)
    for m in methods:
        g=[r for r in rows if r[2]==m]
        print(m,[statistics.mean(r[k] for r in g) for k in range(5,10)],statistics.median(r[-1] for r in g))
    assert all(r[3]==r[4] for r in rows)

if __name__=='__main__':
    torch.set_grad_enabled(False)
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    bench(model.lm_head.weight,xs)
