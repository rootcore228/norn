import sys; sys.path.insert(0,'scripts')
import common, torch, numpy as np, math
L=common.load_model()
FFN=('gate_proj','up_proj','down_proj')
def qw(w,bits,mode='per_channel'):
    x=w.float().numpy(); qmax=(1<<(bits-1))-1
    if mode=='per_channel':
        amax=np.max(np.abs(x),axis=1,keepdims=True)
    else:
        amax=np.max(np.abs(x))
    s=np.where(amax>0,amax/qmax,1.0)
    return torch.from_numpy((np.rint(np.clip(x/s,-qmax,qmax))*s).astype(np.float32)).to(w.dtype)
for nwin in (3,6):
    ch=common.windows(L.ids,nwin)
    b=common.perplexity(L.model,ch)
    saved={}; 
    for n,m in L.model.named_modules():
        if isinstance(m,torch.nn.Linear) and n.rsplit('.',1)[-1] in FFN:
            saved[n]=m.weight.data.clone(); m.weight.data=qw(m.weight.data,4)
    a=common.perplexity(L.model,ch)
    for n,m in L.model.named_modules():
        if n in saved: m.weight.data=saved[n]
    print(f"nwin={nwin}: fp32={b['perplexity']:.3f} int4w={a['perplexity']:.3f} ratio={a['perplexity']/b['perplexity']:.3f}", flush=True)
    if nwin==3: break
