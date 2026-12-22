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
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.bfloat16 if os.getenv("BF16") else torch.float32,use_safetensors=True).eval()
    print("CPU dtype",model.lm_head.weight.dtype)
    layers=[b.mlp for b in model.model.layers]
    assert len(layers)==24 and model.config.intermediate_size==4864
    original=[b.forward for b in layers]
    requests=[tok(q,return_tensors='pt').input_ids for q in qs]
    # Allowed relative RMS tail estimates. No dense oracle in sparse modes.
    modes={'full':0.,'soc10':.10,'soc001':.001}
    counts=[]
    def select(self,x):
        a=x.flatten(0,1)
        idx,tail=self.geometry
        g,u,d=self.gate_proj.weight,self.up_proj.weight,self.down_proj.weight.T
        n=len(g)
        # Isotropic Gaussian proxy for contribution energy per token,
        # with gate/up covariance. Ignores cross-neuron correlations.
        scale=a.float().square().sum(1).square().sum()/a.size(1)**2
        y=None
        start=0
        # SOC starts with half the predicted energy.
        stop=int(torch.searchsorted(-tail,-.5*tail[0]))+1
        while True:
            stop=min(n-1,max(start+1,stop))
            ids=idx[start:stop].sort().values
            act=self.act_fn(a@g.index_select(0,ids).T)*(a@u.index_select(0,ids).T)
            part=act@d.index_select(0,ids)
            y=part if y is None else y+part
            # V6 adds only new rows until estimated residual meets budget.
            budget=target**2*y.float().square().sum()/scale.clamp_min(1e-30)
            if stop==n-1 or tail[stop]<=budget:
                counts.append(stop)
                return y.view_as(x)
            start=stop
            stop=int(torch.searchsorted(-tail,-budget))
    t=time.perf_counter()
    for b,fn in zip(layers,original):
        b.standard=fn
        g,u,d=b.gate_proj.weight,b.up_proj.weight,b.down_proj.weight.T
        g,u,d=g.float(),u.float(),d.float()
        score=(g.square().sum(1)*u.square().sum(1)+2*(g*u).sum(1).square())*d.square().sum(1)
        val,idx=score.sort(descending=True)
        tail=val.double().flip(0).cumsum(0).flip(0)
        b.geometry=(idx,tail)
    print('index MiB',sum(w.numel()*w.element_size() for b in layers for w in b.geometry)/2**20)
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
    with open('swiglu_soc24.csv','w') as f:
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
        if m!="full":
            print("layers at sparse cap (4863/4864)",sum(k==4863 for r in group for k in r[5:]),"/2400")
if __name__=='__main__':main()
