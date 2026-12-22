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
    def run(x,method):
        if method=='flat38':
            c=e.centers@x
            seq=(c*e.norms).topk(38).indices.tolist()
            z=torch.cat([e.blocks[j]@x for j in seq])
            pos=int(z.argmax())
            for j in seq:
                if pos<len(e.ids[j]):return int(e.ids[j][pos])
                pos-=len(e.ids[j])
            raise RuntimeError('invalid token')
        if method=='full':return int((w@x).argmax())
        s=(e.centers@x)*e.norms
        active,_=close(s,method=='local')
        order=s.topk(len(active),sorted=False).indices.contiguous()
        return e.choose(len(order),order.data_ptr(),e.ptr[0].data_ptr(),e.ptr[1].data_ptr(),e.size.data_ptr(),x.data_ptr())
    audit=[]
    for x in xs:
        s=(e.centers@x)*e.norms
        u,b=close(s,False)
        v,a=close(s,True)
        assert torch.equal(u,v.sort().values) and b[0]==a[0]
        audit.append([len(v),a[0],len(t)*(b[0]+1),a[1],a[2]])
    rng=random.Random(45)
    methods=['full','flat38','local']
    for m in methods:
        for x in xs[:3]:run(x,m)
    rows=[]
    for rep in range(3):
        for i in rng.sample(range(100),100):
            x=xs[i]
            result={}
            for m in rng.sample(methods,3):
                start=time.perf_counter()
                token=run(x,m)
                result[m]=(token,1000*(time.perf_counter()-start))
            rows.append([i,rep,qs[i],audit[i][0],*[v for m in methods for v in result[m]]])
        print('round',rep+1,'/ 3')
    with open('holdout100.csv','w',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['id','rep','prompt','local_cones','ref','full_ms','flat','flat_ms','local','local_ms'])
        writer.writerows(rows)
    for j,m in enumerate(methods):
        k=4+2*j
        bad=sorted({r[0] for r in rows if r[k]!=r[4]})
        times=[r[k+1] for r in rows]
        ratio=sum(r[5] for r in rows)/sum(times)
        print(f'{m}: {100-len(bad)}/100 mean={statistics.mean(times):.3f} ms median={statistics.median(times):.3f} ms speedup={ratio:.2f}x')
        if j:print('miss IDs',bad,'target', 'PASS' if not bad and ratio>=25 else 'FAIL')
    print('local cones mean',statistics.mean(a[0] for a in audit))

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
