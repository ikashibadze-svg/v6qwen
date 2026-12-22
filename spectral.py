"""Resolve the last GPT-2 token while leaving contributions to the last MLP unread."""
import csv, math, random, statistics, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from soc_v6 import prompts, forward

class SpectralClosure:
    def __init__(self, model):
        self.model=model
        self.tr=model.transformer
        self.last=self.tr.h[-1]
        self.P=self.last.mlp.c_proj.weight
        self.W=model.lm_head.weight
        self.gamma=self.tr.ln_f.weight
        self.eps=self.tr.ln_f.eps
        self.gain=(self.P-self.P.mean(1,keepdim=True)).norm(dim=1)
        self.axes=torch.cat([(w*self.gamma).norm(dim=1) for w in self.W.split(2048)])
        self.max_axis=float(self.axes.max())
        # ||B||_2 by double precision SVD, including a numerical margin.
        p=self.P.double()
        centered=p-p.mean(1,keepdim=True)
        normalized=centered/self.gain.double()[:,None]
        self.sigma=float(torch.linalg.matrix_norm(normalized,ord=2))*1.00001
        print("spectral bound",self.sigma,flush=True)

    def start(self,ids):
        t=self.tr
        h=t.drop(t.wte(ids)+t.wpe(torch.arange(ids.size(1))[None]))
        for block in t.h[:-1]:
            h=block(h,use_cache=False)[0]
        b=self.last
        # Only the last residual position feeds the requested token.
        s=(h+b.attn(b.ln_1(h),use_cache=False)[0])[0,-1]
        a=b.mlp.act(b.mlp.c_fc(b.ln_2(s)))
        return s,a

    def solve(self,base,a,record=None):
        # Missing coefficients may independently range between -abs(a) and +abs(a).
        impact=a.abs()*self.gain
        order=impact.argsort(descending=True)
        tail=impact[order].double().flip(0).cumsum(0).flip(0)
        l2=impact[order].double().square().flip(0).cumsum(0).flip(0).sqrt()
        tail=torch.minimum(tail,l2*self.sigma)
        active=None
        low=high=None
        h=base+self.last.mlp.c_proj.bias
        used=0
        scored=0
        while True:
            length=len(order)-used
            # Acquire the smallest prefix that cuts the remaining uncertainty
            # by a factor of 32. After the first pass use the observed top gap.
            if used==0:
                # Budget only for choosing the initial work set. Decisions still use bounds.
                radius=0.75*float((h-h.mean()).norm())/(math.sqrt(len(h))*self.max_axis)
                end=min(len(order),max(1,int((tail>radius).sum())))
            else:
                wanted=float(tail[used])/32
                if gap>0:
                    wanted=min(wanted,gap*norm/(4*math.sqrt(len(h))*self.max_axis))
                end=max(used+1,int((tail>wanted).sum()))
                if len(order)-end<16:end=len(order)
            idx=order[used:end]
            h=h+a[idx]@self.P.index_select(0,idx)
            used=end
            x=self.tr.ln_f(h)
            if active is None:
                active=torch.arange(len(self.W))
                z=self.W@x
            else:
                z=(self.W@x)[active] if len(active)>10000 else self.W.index_select(0,active)@x
            scored+=len(self.W) if len(active)>10000 else len(active)
            if used==len(order):
                # Recompute in the native reduction order when closure failed.
                s=base
                native=s+self.last.mlp.c_proj(a)
                return int((self.W@self.tr.ln_f(native)).argmax()),used,scored+len(self.W),False
            norm=math.sqrt(float((h-h.mean()).square().sum())+len(h)*self.eps)
            r=float(tail[used])
            # Chord bound on the normalized augmented vector over the entire ball.
            chord=math.sqrt(2-2*math.sqrt(max(0,1-(r/norm)**2))) if r<norm else 2.
            width=math.sqrt(len(h))*chord*self.axes[active]+.002
            lo,hi=z-width,z+width
            if low is not None:
                lo,hi=torch.maximum(low,lo),torch.minimum(high,hi)
            if record is not None:record.append((used,active,lo,hi))
            keep=hi>=lo.max()
            if not bool(keep.any()) or bool((lo>hi).any()):raise ArithmeticError('empty intervals')
            active,low,high=active[keep],lo[keep],hi[keep]
            if len(active)==1:
                return int(active[0]),used,scored,True
            first,second=z[keep].topk(2).values.tolist()
            gap=first-second

    def run(self,ids):
        return self.solve(*self.start(ids))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    model=AutoModelForCausalLM.from_pretrained('gpt2',use_safetensors=True).eval()
    tok=AutoTokenizer.from_pretrained('gpt2')
    xs=[tok(s,return_tensors='pt').input_ids for s in prompts()]
    engine=SpectralClosure(model)
    refs=[]
    audit=[]
    for i,x in enumerate(xs):
        logits=model(x,use_cache=False).logits[0,-1]
        refs.append(int(logits.argmax()))
        tr=[]
        j,n,c,closed=engine.solve(*engine.start(x),record=tr)
        for used,ids,lo,hi in tr:
            assert ((lo<=logits[ids]) & (logits[ids]<=hi)).all(),(i,used)
        audit.append((i,j,refs[-1],n,c,closed,' '.join(str(k)+'/'+str(len(s)) for k,s,_,_ in tr)))
        if i<3:print(audit[-1],flush=True)
    print('closed, matches, mean used, min, max',sum(a[5] for a in audit),sum(a[1]==a[2] for a in audit),
          statistics.mean(a[3] for a in audit),min(a[3] for a in audit),max(a[3] for a in audit),flush=True)
    with open('spectral_audit.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['index','token','reference','used','rows_scored','closed','used/active_before'])
        w.writerows(audit)
    rng=random.Random(22)
    rows=[]
    for rep in range(2):
        order=list(range(len(xs)))
        rng.shuffle(order)
        for i in order:
            methods=['full','closure']
            rng.shuffle(methods)
            for name in methods:
                t=time.perf_counter()
                j=(forward(model,None,xs[i],'full') if name=='full' else engine.run(xs[i]))[0]
                ms=1000*(time.perf_counter()-t)
                rows.append((rep,i,name,j,refs[i],ms))
        print('round',rep+1,flush=True)
    with open('spectral_times.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['rep','index','mode','token','reference','ms'])
        w.writerows(rows)
    for name in ['full','closure']:
        values=[r[-1] for r in rows if r[2]==name]
        print(name,statistics.mean(values),statistics.median(values))
    assert all(r[3]==r[4] for r in rows)

if __name__=='__main__':
    main()
