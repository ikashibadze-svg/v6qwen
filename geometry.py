"""Layer 9 gate using only hidden-state directions. No intermediate vocabulary scan."""
from soc_v6 import *
def dynamic(model,soc,ids,bound=None):
    tr=model.transformer
    h=tr.drop(tr.wte(ids)+tr.wpe(torch.arange(ids.size(1))[None]))
    for depth,block in enumerate(tr.h,1):
        h=block(h,use_cache=False)[0]
        if depth==8:
            a=tr.ln_f(h[0,-1])
        if depth==9:
            b=tr.ln_f(h[0,-1])
            shift=float((a/a.norm()-b/b.norm()).norm())
            if bound is None:
                return shift
            if shift<=bound:
                break
    x=b if depth==9 else tr.ln_f(h[0,-1])
    j,n,f=soc.select(x)
    return j,depth,n,f

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained('gpt2')
    model=AutoModelForCausalLM.from_pretrained('gpt2',use_safetensors=True).eval()
    soc=SOC(model.lm_head.weight)
    xs=[tok(q,return_tensors='pt').input_ids for q in prompts()]
    # Precommit to the second-smallest normalized shift of ten calibration prompts.
    shifts=sorted(dynamic(model,soc,x) for x in xs[:10])
    bound=shifts[1]
    print('calibration',shifts,flush=True)
    refs=[int(model(x,use_cache=False).logits[0,-1].argmax()) for x in xs[10:]]
    rng=random.Random(123)
    modes=['full','soc','geometry']
    rows=[]
    for rep in range(3):
        order=list(range(10,len(xs)))
        rng.shuffle(order)
        for i in order:
            rng.shuffle(modes)
            for name in modes:
                t=time.perf_counter()
                j,d,n,f=dynamic(model,soc,xs[i],bound) if name=='geometry' else forward(model,soc,xs[i],name)
                ms=(time.perf_counter()-t)*1000
                rows.append(dict(i=i,rep=rep,mode=name,ms=ms,depth=d,id=j,ref=refs[i-10],size=n,fallback=f))
        print('round',rep+1,flush=True)
    pathlib.Path('geometry.json').write_text(json.dumps(rows))
    for name in modes:
        g=[r for r in rows if r['mode']==name]
        print(name,'mismatches',sorted({r['i'] for r in g if r['id']!=r['ref']}),'exits',sum(r['depth']==9 for r in g)//3,
              'mean',statistics.mean(r['ms'] for r in g),'median',statistics.median(r['ms'] for r in g))
    assert all(r['id']==r['ref'] for r in rows if r['mode']!='geometry')
if __name__=='__main__':
    main()
