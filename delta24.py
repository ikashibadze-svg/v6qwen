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
    from copy import deepcopy
    from transformers import DynamicCache
    prefix="Read the following instruction carefully. Give a clear, accurate and concise answer in plain English. If information is missing, state what is missing.\nInstruction:\n"
    def encode(q):return tok(prefix+q+"\nAnswer:",return_tensors="pt").input_ids
    p=tok(prefix,return_tensors="pt").input_ids
    ref=encode("Describe the role of the sun in the water cycle.")
    seen={tuple(encode(q)[0].tolist()) for q in data[:1200]+prompts()}
    seen.add(tuple(ref[0].tolist()))
    requests=[]
    for q in data[1200:]:
        ids=encode(q)
        key=tuple(ids[0].tolist())
        if key not in seen:
            seen.add(key)
            requests.append(ids)
        if len(requests)==100:break
    n=p.size(1)
    while n and not all(torch.equal(x[:,:n],p[:,:n]) for x in requests+[ref]):n-=1
    assert n and len(requests)==100
    import gc,ctypes
    del seen,data,tok,raw
    gc.collect()
    if os.getenv("LOCAL_MMAP"):ctypes.CDLL(None).malloc_trim(0)
    dtype=torch.bfloat16 if os.getenv('BF16')=='1' else torch.float32
    if os.getenv("LOCAL_MMAP")=="1":
        from transformers import AutoConfig
        assert dtype==torch.bfloat16
        cfg=AutoConfig.from_pretrained(name)
        with torch.device("meta"):
            model=AutoModelForCausalLM.from_config(cfg,torch_dtype=dtype).eval()
        path=name+"/model.safetensors"
        with open(path,"rb") as f:
            length=int.from_bytes(f.read(8),"little")
            header=json.loads(f.read(length))
        buf=torch.from_file(path,size=os.path.getsize(path),dtype=torch.uint8)
        weights={}
        for key,info in header.items():
            if key=="__metadata__":continue
            lo,hi=info["data_offsets"]
            assert info["dtype"]=="BF16"
            weights[key]=buf[8+length+lo:8+length+hi].view(dtype).reshape(info["shape"])
        weights["lm_head.weight"]=weights["model.embed_tokens.weight"]
        model.load_state_dict(weights,assign=True)
        rotary=model.model.rotary_emb
        rotary.inv_freq=rotary.rope_init_fn(cfg,device="cpu")[0]
    else:
        model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=dtype,use_safetensors=True).eval()
    blocks=model.model.layers
    assert len(blocks)==24
    print('dtype',dtype,'prefix tokens',n,'mean length',statistics.mean(x.size(1) for x in requests))
    modules=[m for b in blocks for m in (b.self_attn.q_proj,b.self_attn.k_proj,b.self_attn.v_proj,b.self_attn.o_proj,b.mlp.gate_proj,b.mlp.up_proj,b.mlp.down_proj)]
    original={m:m.forward for m in modules}
    t=time.perf_counter()
    cache=model.model(p[:,:n],past_key_values=DynamicCache(),use_cache=True).past_key_values
    print('prefix build s',time.perf_counter()-t)
    memory={}
    def capture(m,args,y):
        memory[m]=(args[0].clone(),y.clone())
    t=time.perf_counter()
    hooks=[m.register_forward_hook(capture) for m in modules]
    model.model(ref[:,n:],past_key_values=deepcopy(cache),use_cache=True)
    for hook in hooks:hook.remove()
    assert len(memory)==168
    print('extra reference s',time.perf_counter()-t,'MiB',sum(x.numel()*x.element_size() for pair in memory.values() for x in pair)/2**20)
    def delta(m,x):
        # Align suffix from the right. Unaligned leading rows always run dense.
        a,b=memory[m]
        k=min(a.size(1),x.size(1))
        z=x[:,-k:]
        a,b=a[:,-k:],b[:,-k:]
        diff=z-a
        d=x.size(-1)
        out=m.weight.size(0)
        stats[0]+=x.size(1)*d*out
        stats[3]+=1
        if mode=='exact':
            # Only identical rows are reused, avoiding FP reassociation.
            same=(z==a).all(-1)[0]
            count=int(same.sum())
            if not count:return original[m](x)
            stats[1]+=count*d*out
            if count==x.size(1):return b.clone()
            mask=torch.zeros(x.size(1),dtype=torch.bool)
            mask[-k:]=same
            y=x.new_empty(1,x.size(1),out)
            y[:,mask]=b[:,same]
            y[:,~mask]=original[m](x[:,~mask])
            return y
        # SOC: smallest coordinate prefix retaining 99% of delta energy.
        energy=diff.float().square().sum((0,1))
        v,idx=energy.sort(descending=True)
        cum=v.cumsum(0)
        r=int(torch.searchsorted(cum,.99*cum[-1]))+1 if cum[-1]>0 else 0
        if r>=d:return original[m](x)
        stats[1]+=k*(d-r)*out
        stats[2]+=1
        ids=idx[:r].sort().values
        y=(b.float()+diff.index_select(-1,ids).float()@m.weight.index_select(1,ids).float().T).to(x.dtype) if r else b.clone()
        if k<x.size(1):y=torch.cat((original[m](x[:,:-k]),y),1)
        return y
    modes=['full','prefix','exact','delta99']
    wrapped={m:types.MethodType(delta,m) for m in modules}
    mode=''
    stats=[]
    def predict(x,kind):
        nonlocal mode,stats
        mode=kind
        stats=[0]*4
        for m in modules:m.forward=wrapped[m] if mode in modes[2:] else original[m]
        start=time.perf_counter()
        if mode=='full':h=model.model(x,use_cache=False).last_hidden_state
        else:
            assert torch.equal(x[:,:n],p[:,:n])
            h=model.model(x[:,n:],past_key_values=deepcopy(cache),use_cache=True).last_hidden_state
        token=int(model.lm_head(h[:,-1]).argmax())
        ms=1000*(time.perf_counter()-start)
        if mode in modes[2:]:assert stats[3]==168
        return token,ms,100*stats[1]/max(1,stats[0])
    for m in modes:predict(requests[0],m)
    rng=random.Random(911)
    rows=[]
    with open('delta24.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['id','mode','ref','token','ms','saved_suffix_linear_pct','tokens'])
        for i,x in enumerate(requests):
            res={m:predict(x,m) for m in rng.sample(modes,len(modes))}
            for m,v in res.items():
                row=[i,m,res['full'][0],*v,x.size(1)]
                rows.append(row)
                wr.writerow(row)
            if (i+1)%5==0:
                f.flush()
                print('completed',i+1,flush=True)
    assert cache.get_seq_length()==n
    avg={m:statistics.mean(r[4] for r in rows if r[1]==m) for m in modes}
    for m in modes:
        group=[r for r in rows if r[1]==m]
        bad=[r[0] for r in group if r[2]!=r[3]]
        print(m,'match',100-len(bad),'ms',round(avg[m],3),'vs full',round(avg['full']/avg[m],3),'vs prefix',round(avg['prefix']/avg[m],3),'suffix linear saved %',round(statistics.mean(r[5] for r in group),3),'miss',bad)
if __name__=='__main__':main()
