"""Full prompt prefill and next-token head, one request per timed call."""
import torch,time,csv,random,statistics,types,os
from transformers import AutoTokenizer,AutoModelForCausalLM
from soc_v6 import prompts
name='Qwen/Qwen2.5-0.5B'
@torch.inference_mode()
def main():

    import sys,json,hashlib
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    raw=open(sys.argv[1],'rb').read()
    if hashlib.sha256(raw).hexdigest()!='2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419':
        raise ValueError('Alpaca dataset checksum differs from original split')
    data=sorted({r['instruction'].strip() for r in json.loads(raw) if not r['input'].strip()})
    random.Random(12345).shuffle(data)
    tok=AutoTokenizer.from_pretrained(name)
    tok.pad_token=tok.eos_token
    tok.padding_side='right'
    seen={tuple(x) for x in tok(data[:1000]+prompts()).input_ids}
    qs=[]
    for q in data[1000:]:
        ids=tuple(tok(q).input_ids)
        if ids and ids not in seen:
            seen.add(ids)
            qs.append(q)
        if len(qs)==100:break
    assert len(qs)==100
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,use_safetensors=True).eval()
    layers=[b.mlp for b in model.model.layers]
    assert len(layers)==24 and model.config.intermediate_size==4864
    original=[b.forward for b in layers]
    requests=[tok(q,return_tensors='pt').input_ids for q in qs]
    modes={'full':0.,'sparse':.99,'tight':.999999}
    def select(self,x):
        # Shared coordinate set across this prompt. Never read the true activations for ranking.
        a=x.flatten(0,1)
        cols=a.square().sum(0).topk(128,sorted=False).indices
        short=a.index_select(1,cols)
        g=self.gate_proj.weight
        u=self.up_proj.weight
        d=self.down_proj.weight
        estimate=self.act_fn(short@g.index_select(1,cols).T)*(short@u.index_select(1,cols).T)
        impact=estimate.square().sum(0)*self.gain
        values,order=impact.sort(descending=True)
        # Smallest prefix under the estimated residual energy budget.
        cumulative=values.double().cumsum(0)
        k=int(torch.searchsorted(cumulative,cumulative[-1]*target))+1
        if not cumulative[-1] or k>=len(order):
            counts.append(len(order))
            return self.standard(x)
        active=order[:k].sort().values
        counts.append(k)
        h=self.act_fn(a@g.index_select(0,active).T)*(a@u.index_select(0,active).T)
        return (h@d.index_select(1,active).T).view_as(x)
    t=time.perf_counter()
    for b,fn in zip(layers,original):
        b.standard=fn
        b.gain=b.down_proj.weight.square().sum(0)
    print('prepare seconds',time.perf_counter()-t)
    def predict(ids,mode):
        nonlocal target
        target=modes[mode]
        for b in layers:b.forward=b.standard if mode=='full' else types.MethodType(select,b)
        counts.clear()
        start=time.perf_counter()
        h=model.model(ids,use_cache=False).last_hidden_state
        token=int(model.lm_head(h[:,-1]).argmax())
        elapsed=(time.perf_counter()-start)*1000
        assert mode=='full' or len(counts)==24
        return token,elapsed,counts.copy() if counts else [4864]*24
    counts=[]
    target=0.
    rng=random.Random(911)
    rows=[]
    for mode in modes:predict(requests[0],mode)
    with open('ffn24.csv','w') as f:
        wr=csv.writer(f)
        wr.writerow(['id','mode','ref','token','ms']+['L'+str(i) for i in range(24)])
        for i,ids in enumerate(requests):
            result={m:predict(ids,m) for m in rng.sample(list(modes),len(modes))}
            for m,(j,ms,ks) in result.items():
                row=[i,m,result['full'][0],j,ms,*ks]
                rows.append(row)
                wr.writerow(row)
            if (i+1)%10==0:
                f.flush()
                print('completed',i+1,flush=True)
    for m in modes:
        group=[r for r in rows if r[1]==m]
        bad=[r[0] for r in group if r[2]!=r[3]]
        avg=statistics.mean(r[4] for r in group)
        if m=='full':base=avg
        print(m,'match',100-len(bad),'/100 mean ms',round(avg,3),'speedup',round(base/avg,3),
              'mean neurons',round(statistics.mean(k for r in group for k in r[5:]),1),'misses',bad)
if __name__=='__main__':main()
