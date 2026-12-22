"""Audit the final norm and a reconstructed previous-layer shortlist on Qwen."""
import csv, random, statistics, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from soc_v6 import prompts

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    name='Qwen/Qwen2.5-0.5B'
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,use_safetensors=True).eval()
    tok=AutoTokenizer.from_pretrained(name)
    W=model.lm_head.weight
    first=[' the',' ',' the',' and'," '",' the',' (',' (',' the',' the']
    second=[' Paris',' ',' mainly',' Celsius'," '",' __',' `',' __',' rel',' a']
    rows=[]
    rng=random.Random(56)
    for i,q in enumerate(prompts()[:10]):
        out=model(**tok(q,return_tensors='pt'),output_hidden_states=True,use_cache=False)
        ref=int(out.logits[0,-1].argmax())
        final=out.hidden_states[-1][0,-1]
        prev=model.model.norm(out.hidden_states[-2][0,-1])
        doubled=int((W@model.model.norm(final)).argmax())
        assert int((W@final).argmax())==ref
        print(i,repr(tok.decode([ref])),repr(tok.decode([doubled])),flush=True)
        assert tok.decode([ref])==second[i] and tok.decode([doubled])==first[i]
        base=W@prev
        def update(scores):
            ids=scores.topk(1024,sorted=False).indices
            diff=final-prev
            active=torch.where(diff.abs()>0.001)[0]
            mat=W.index_select(0,ids)
            if len(active)<len(diff):mat=mat.index_select(1,active)
            return int(ids[(scores[ids]+mat@diff[active]).argmax()])
        def direct():
            ids=base.topk(1024,sorted=False).indices
            return int(ids[(W.index_select(0,ids)@final).argmax()])
        methods={'full':lambda:int((W@final).argmax()),'warm_delta':lambda:update(base),
                 'cold_delta':lambda:update(W@prev),'warm_direct':direct}
        if i==0:
            for fn in methods.values():fn()
        for rep in range(3):
            order=list(methods)
            rng.shuffle(order)
            for mode in order:
                start=time.perf_counter()
                j=methods[mode]()
                ms=(time.perf_counter()-start)*1000
                rows.append([i,rep,mode,j,ref,doubled,ms])
    with open('qwen_reference.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['prompt_index','rep','method','token','reference','double_norm_token','head_ms'])
        w.writerows(rows)
    for mode in methods:
        group=[r for r in rows if r[2]==mode]
        print(mode,sum(r[3]==r[4] for r in group)//3,statistics.mean(r[-1] for r in group))
if __name__=='__main__':
    main()
