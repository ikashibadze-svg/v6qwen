from network10 import graph,Combined,ct,subprocess,tempfile,torch,time,random,statistics,csv,name,prompts,AutoTokenizer,AutoModelForCausalLM

def bench(w,xs):
    assert xs.shape==(10,896) and xs.is_contiguous() and xs.dtype==torch.float32 and not xs.is_cuda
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
    def close(s,local):
        out=torch.empty(2048,dtype=torch.long)
        a=(I*3)()
        args=(s.data_ptr(),t.data_ptr(),len(t))
        if local:n=lib.frontier(*args,off.data_ptr(),edges.data_ptr(),out.data_ptr(),a)
        else:n=lib.propagate(*args,3,out.data_ptr(),a)
        assert 0<n<=2048
        return out[:n],tuple(a)
    def run(x,method):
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
    print(audit,flush=True)
    rng=random.Random(45)
    methods=['full','scan','local']
    for m in methods:run(xs[0],m)
    rows=[]
    for rep in range(5):
        for i in rng.sample(range(10),10):
            z={}
            for m in rng.sample(methods,3):
                start=time.perf_counter()
                j=run(xs[i],m)
                z[m]=(j,1000*(time.perf_counter()-start))
            rows.append([rep,i,*audit[i],*[x for m in methods for x in z[m]]])
    with open('frontier10.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['rep','prompt','active','rounds','scan_tests','edge_events','local_tests','ref','full_ms','scan','scan_ms','local','local_ms'])
        writer.writerows(rows)
    for i in [4,5,6,8,10,12]:print(i,statistics.mean(r[i] for r in rows),statistics.median(r[i] for r in rows))
    assert all(r[7]==r[9]==r[11] for r in rows)
    for local in (False,True):
        scores=[(e.centers@x)*e.norms for x in xs]
        start=time.perf_counter()
        for _ in range(100):
            for s in scores:close(s,local)
        print('closure only us',local,(time.perf_counter()-start)*1000)
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(name)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    xs=torch.stack([model.model(**tok(q,return_tensors='pt'),use_cache=False).last_hidden_state[0,-1] for q in prompts()[:10]])
    bench(model.lm_head.weight,xs)
