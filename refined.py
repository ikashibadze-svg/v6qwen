"""Refine the SOC shortlist in float64 before deciding whether full FP32 is needed."""
from soc_v6 import SOC, prompts, forward, torch, AutoTokenizer, AutoModelForCausalLM
import json, random, statistics, time, pathlib

class Refined(SOC):
    def select(self,x):
        z=self.scores(x)
        radius=self.err*x.norm()+1e-4
        ids=torch.where(z+radius>=(z-radius).max())[0]
        if len(ids)==1:
            return int(ids[0]),1,False
        products=self.W.index_select(0,ids).double()*x.double()
        scores=products.sum(dim=1)
        # gamma(2*768) < 1e-4 in FP32. Account for both competitors.
        eps=1e-4*products.abs().sum(dim=1)+1e-6
        best=scores.argmax()
        upper=scores+eps
        upper[best]=-torch.inf
        if scores[best]-eps[best]>upper.max():
            return int(ids[best]),len(ids),False
        return int((self.W@x).argmax()),len(ids),True

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained('gpt2')
    model=AutoModelForCausalLM.from_pretrained('gpt2',use_safetensors=True).eval()
    start=time.perf_counter()
    soc=Refined(model.lm_head.weight)
    print('index seconds',time.perf_counter()-start,flush=True)
    assert soc.select(torch.zeros(768))==(0,50257,True)
    xs=[tok(q,return_tensors='pt').input_ids for q in prompts()]
    refs=[int(model(x,use_cache=False).logits[0,-1].argmax()) for x in xs]
    rng=random.Random(42)
    rows=[]
    for name in ['full','soc']:
        for x in xs[:3]:forward(model,soc,x,name)
    for rep in range(4):
        order=list(range(len(xs)))
        rng.shuffle(order)
        for i in order:
            modes=['full','soc']
            if rng.random()<.5:modes.reverse()
            for name in modes:
                start=time.perf_counter()
                j,d,n,f=forward(model,soc,xs[i],name)
                ms=(time.perf_counter()-start)*1000
                rows.append(dict(i=i,rep=rep,mode=name,ms=ms,depth=d,id=j,ref=refs[i],size=n,fallback=f))
        print('round',rep+1,flush=True)
    pathlib.Path('refined.json').write_text(json.dumps(rows))
    for name in modes:
        g=[r for r in rows if r['mode']==name]
        print(name,'mismatches',sorted({r['i'] for r in g if r['id']!=r['ref']}),
              'fallbacks',sum(r['fallback'] for r in g)//4,
              'mean',statistics.mean(r['ms'] for r in g),'median',statistics.median(r['ms'] for r in g))
    assert all(r['id']==r['ref'] for r in rows)
if __name__=='__main__':
    main()
