"""Control experiment with no access to current logits during candidate selection."""
import csv, random, statistics, time, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from soc_v6 import prompts

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    name=os.environ.get('MODEL','gpt2')
    model=AutoModelForCausalLM.from_pretrained(name,use_safetensors=True).eval()
    tok=AutoTokenizer.from_pretrained(name)
    W=model.get_output_embeddings().weight
    assert model.get_output_embeddings().bias is None
    print(name, W.shape,flush=True)
    rows=[]
    rng=random.Random(86)
    for i,q in enumerate(prompts()):
        ids=tok(q,return_tensors='pt').input_ids
        if ids.size(1)<2:continue
        hs=model.base_model(ids,use_cache=False).last_hidden_state[0]
        # Causal final states of two adjacent positions. No model pass in head timings.
        prev,x=hs[-2],hs[-1]
        cache=W@prev
        def full():return int((W@x).argmax())
        def choose(scores):return scores.topk(1024,sorted=False).indices
        subset=choose(cache)
        def direct(idx):return int(idx[(W.index_select(0,idx)@x).argmax()])
        def delta(idx):
            change=x-prev
            a=torch.where(change!=0)[0]
            local=W.index_select(0,idx)
            if a.numel()!=W.shape[1]:local=local.index_select(1,a)
            return int(idx[(cache[idx]+local@change[a]).argmax()])
        methods={'full':full,'warm_direct':lambda:direct(choose(cache)),
                 'warm_delta':lambda:delta(choose(cache)),
                 'cold_direct':lambda:direct(choose(W@prev)),
                 'only_direct':lambda:direct(subset),'only_delta':lambda:delta(subset)}
        ref=full()
        if i==0:
            for fn in methods.values():fn()
        for rep in range(2):
            names=list(methods)
            rng.shuffle(names)
            for method in names:
                t=time.perf_counter()
                j=methods[method]()
                ms=(time.perf_counter()-t)*1000
                rows.append((i,rep,method,int((x!=prev).sum()),bool((subset==ref).any()),j,ref,ms))
    with open('cache_control.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['i','rep','mode','active','contains_reference','id','reference','ms'])
        w.writerows(rows)
    for method in methods:
        g=[r for r in rows if r[2]==method]
        print(method,len(g)//2,sum(r[5]==r[6] for r in g)//2,statistics.mean(r[3] for r in g),statistics.mean(r[-1] for r in g))
if __name__=='__main__':main()
