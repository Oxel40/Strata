# trunk_from_official.py: Section 1 tensors of a .strata pack rebuilt from the official checkpoint (E4M3 round trip on the qscale linears, as Mistral's serving path).
import glob,json,struct,numpy as np,torch
import repack_ncx_trunk as R
class Ckpt:
    def __init__(s,d):
        s.t={}
        for p in sorted(glob.glob(d+"/consolidated-*.safetensors")):
            b=np.memmap(p,dtype=np.uint8,mode="r"); h=struct.unpack("<Q",b[:8])[0]
            for k,v in json.loads(bytes(b[8:8+h])).items():
                if k!="__metadata__": s.t[k]=(b,8+h+v["data_offsets"][0],8+h+v["data_offsets"][1],v["dtype"],v["shape"])
    def raw(s,k): b,a,z,_,_=s.t[k]; return b[a:z]
    def get(s,k):
        t=torch.from_numpy(np.array(s.raw(k))).view({"BF16":torch.bfloat16,"F32":torch.float32}[s.t[k][3]]).view(s.t[k][4]).float(); q=k[:-7]+".qscale_weight"
        if k.endswith(".weight") and q in s.t:
            qs=s.get(q); n,c=qs.shape; x=qs.view(n,1,c,1); w=t.view(n,t.shape[0]//n,c,t.shape[1]//c)
            t=((w/x).clamp(-448,448).to(torch.float8_e4m3fn).float()*x).reshape(t.shape)
        return t
    def trunk(s,name):  # a pack tensor from the checkpoint; None when it has no counterpart
        if name.endswith("attention.w_gdp_in.weight"):
            p=name[:-len("w_gdp_in.weight")]; return torch.cat([s.get(p+x+".weight") for x in ("wq","wk","wv","wo_gate","w_decay","w_beta")])
        if name.endswith("routed_expert_up_proj.weight"): return s.get(name)*s.get(name.replace("up_proj","norm"))
        return s.get(name) if name in s.t else None
def s8k(W):  # rotated S8_K; per 64 weights the best of a few scales at or just below max/127
    out=[]
    for w in W.split(4096):
        x=R.fwht128_cols(w).reshape(-1,4,64); s=x.abs().amax(2)/127; D=(s.amax(1)*1.0005).to(torch.float16).float().clamp(min=2**-24); u0=torch.ceil(s/D[:,None]*255).clamp(1,255)
        be=torch.full_like(s,float("inf")); bu=u0.clone()
        for d in range(0,12):
            u=(u0-d).clamp(1,255); e=(D[:,None]*(u/255))[...,None]; r=((x-torch.round(x/e).clamp(-127,127)*e)**2).sum(2); ok=r<be; be=torch.where(ok,r,be); bu=torch.where(ok,u,bu)
        e=(D[:,None]*(bu/255))[...,None]; q=torch.round(x/e).clamp(-127,127).to(torch.int8).reshape(-1,256); n=len(q); o=np.empty((n,262),np.uint8)
        o[:,:2]=D.to(torch.float16).numpy().view(np.uint8).reshape(n,2); o[:,2:6]=bu.to(torch.uint8).numpy(); o[:,6:]=q.numpy().view(np.uint8); out.append(o)
    return np.concatenate(out).reshape(-1)
bf=lambda W:W.to(torch.bfloat16).view(torch.uint8).reshape(-1).numpy()
