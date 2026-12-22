"""No margin hyperparameter. Open a cone only while its upper bound threatens top-1."""
from adaptive10 import build, prompts
from qwen1000 import Dynamic, name
from transformers import AutoModelForCausalLM,AutoTokenizer
import torch, csv, time, random, statistics

class Witness:
    def __init__(self,W):
        _,self.ids,blocks,_=build(W)
        del blocks
        self.screen=Dynamic(W)
        self.labels=torch.empty(len(W),dtype=torch.long)
        for c,idx in enumerate(self.ids):
            self.labels[idx]=c

    def decide(self,x,whole=False):
        W=self.screen.W
        z=self.screen.scores(x)
        radius=self.screen.err*x.norm()+1e-4
        upper=torch.full((len(self.ids),),-torch.inf)
        ub=z+radius
        floor=float((z-radius).max())
        upper.scatter_reduce_(0,self.labels,ub,reduce='amax')
        best=-float('inf')
        rival=-float('inf')
        winner=None
        opened=rows=0
        for c in upper.argsort(descending=True).tolist():
            if float(upper[c])<(best if whole else max(best,floor)):break
            opened+=1
            idx=self.ids[c]
            if not whole:idx=idx[ub[idx]>=max(best,floor)]
            rows+=len(idx)
            # Tighten the surviving rows, allowing for FP32 reference error.
            prod=W.index_select(0,idx).double()*x.double()
            exact=prod.sum(1)
            e=1.2e-4*prod.abs().sum(1)+1e-6
            lo=exact-e
            hi=exact+e
            j=int(lo.argmax())
            if float(lo[j])>best:
                rival=max(rival,previous_upper if winner is not None else -float('inf'))
                best=float(lo[j])
                winner=int(idx[j])
                previous_upper=float(hi[j])
                hi[j]=-torch.inf
            rival=max(rival,float(hi.max()))
        fallback=rival>=best
        if fallback:winner=int((W@x).argmax())
        return winner,opened,rows,fallback

def bench(W,xs):
    assert xs.shape==(10,896)
    start=time.perf_counter()
    engine=Witness(W)
    print('setup',time.perf_counter()-start)
    rng=random.Random(45)
    rows=[]
    for x in xs[:2]:
        engine.decide(x)
        (W@x).argmax()
    for rep in range(5):
        order=list(range(10))
        rng.shuffle(order)
        for i in order:
            x=xs[i]
            methods=['full','witness']
            rng.shuffle(methods)
            times={}
            for m in methods:
                t=time.perf_counter()
                if m=='full':ref=int((W@x).argmax())
                else:j,k,n,f=engine.decide(x)
                times[m]=(time.perf_counter()-t)*1000
            rows.append([i,rep,ref,j,k,n,int(f),times['full'],times['witness']])
    with open('witness10.csv','w') as out:
        w=csv.writer(out)
        w.writerow(['prompt','rep','reference','token','cones','rows','fallback','full_ms','witness_ms'])
        w.writerows(rows)
    print(sorted(r[:7] for r in rows if r[1]==0))
    for i in [4,5,7,8]:
        print(i,statistics.mean(r[i] for r in rows),statistics.median(r[i] for r in rows))
    assert all(r[2]==r[3] for r in rows)

if __name__=='__main__':
    torch.set_grad_enabled(False)
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    bench(model.lm_head.weight,xs)
