from network10 import graph,Combined,ct,subprocess,tempfile,torch,time,random,statistics,csv,name,prompts,AutoTokenizer,AutoModelForCausalLM

def bench(w,xs,qs):
    assert xs.shape==(100,896) and xs.is_contiguous() and xs.dtype==torch.float32 and not xs.is_cuda
    setup=time.perf_counter()
    e=Combined(w)
    t=graph(e.centers).contiguous()
    start=time.perf_counter()
    off=torch.cat([torch.zeros(1,dtype=torch.long),t.flatten().bincount(minlength=2048).cumsum(0)])
    edges=t.flatten().argsort()//3
    print('CSR ms',1000*(time.perf_counter()-start),'triangles',len(t))
    with tempfile.TemporaryDirectory() as tmp:
        path=tmp+'/p.so'
        subprocess.run(['gcc','-O3','-shared','-fPIC','frontier.c','-o',path],check=True)
        lib=ct.CDLL(path)
        P,I=ct.c_void_p,ct.c_int
        lib.propagate.argtypes=[P,P,I,I,P,P]
        lib.frontier.argtypes=[P,P,I,P,P,P,P]
    print('setup seconds',round(time.perf_counter()-setup,3))
    def close(s,local):
        out=torch.empty(2048,dtype=torch.long)
        a=(I*3)()
        args=(s.data_ptr(),t.data_ptr(),len(t))
        if local:n=lib.frontier(*args,off.data_ptr(),edges.data_ptr(),out.data_ptr(),a)
        else:n=lib.propagate(*args,3,out.data_ptr(),a)
        assert 0<n<=2048
        return out[:n],tuple(a)
    # A separate low-ID block, same size as the centroid table.
    # It is a corpus-dependent heuristic, not a bound.
    blocks=(*e.blocks,w[:len(e.ids)])
    ids=(*e.ids,torch.arange(len(e.ids)))
    ptr=[torch.tensor([v.data_ptr() for v in arrays],dtype=torch.long) for arrays in (blocks,ids)]
    sizes=torch.tensor([len(v) for v in ids])
    def run(x,method):
        if method=='full':return int((w@x).argmax()),2048
        s=(e.centers@x)*e.norms
        n=38 if method=='flat38' else len(close(s,True)[0])
        extra_block=method=='expanded' or (method=='selective' and n<38)
        if method=='selective':n=max(n,38) if n>=38 else 38+(38-n)
        if method=='expanded':
            # Double the larger of the dynamic budget and the flat baseline.
            n=min(len(s),2*max(n,38))
        order=s.topk(n,sorted=False).indices
        if extra_block:order=torch.cat((order,extra))
        j=e.choose(len(order),order.data_ptr(),ptr[0].data_ptr(),ptr[1].data_ptr(),sizes.data_ptr(),x.data_ptr())
        return j,n
    extra=torch.tensor([len(e.ids)])
    methods=['full','flat38','local','expanded','selective']
    rng=random.Random(45)
    for m in methods:run(xs[0],m)
    rows=[]
    for rep in range(3):
        for i in rng.sample(range(100),100):
            x=xs[i]
            results={}
            for m in rng.sample(methods,len(methods)):
                start=time.perf_counter()
                j,n=run(x,m)
                results[m]=(j,n,(time.perf_counter()-start)*1000)
            for m in methods:rows.append([i,rep,m,results['full'][0],*results[m]])
        print('round',rep+1)
    with open('expand100.csv','w') as out:
        writer=csv.writer(out)
        writer.writerow(['id','rep','method','ref','token','cones','ms'])
        writer.writerows(rows)
    for m in methods:
        group=[r for r in rows if r[2]==m]
        bad=sorted({r[0] for r in group if r[3]!=r[4]})
        ms=statistics.mean(r[-1] for r in group)
        if m=='full':base=ms
        print(m,100-len(bad),'of 100',round(ms,4),'ms',round(base/ms,2),'x misses',bad)
    for i in range(100):
        g={r[2]:r for r in rows if r[0]==i and r[1]==0}
        ref=g['full'][3]
        if any(r[4]!=ref for r in g.values()):
            s=(e.centers@xs[i])*e.norms
            rank=int((s>s[e.labels[ref]]).sum())+1
            print('ID',i,'budget',g['local'][5],'required rank',rank,'ref',ref,'expanded',g['expanded'][4])

if __name__=='__main__':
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
    xs=torch.empty(100,896)
    for k in range(0,100,10):
        b=tok(qs[k:k+10],padding=True,return_tensors='pt')
        h=model.model(**b,use_cache=False).last_hidden_state
        xs[k:k+10]=h[torch.arange(10),b.attention_mask.sum(1)-1]
        print('Qwen states',k+10,'/ 100')
    bench(model.lm_head.weight,xs,qs)
