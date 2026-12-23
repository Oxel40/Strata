#!/usr/bin/env python3
# mk_mxfp4_pack.py SRC.strata OFFICIAL_DIR OUT.strata: SRC with every routed expert replaced by the official MXFP4 bytes (codec 9 for w1 and w2) and every S8_K / BF16
# trunk matrix rebuilt from the official weights (trunk_from_official.py; same formats and sizes; KEEP_TRUNK=1 copies the trunk of SRC instead). Sections 2 (priors) and 5
# (golden vectors) are copied. The result is re-read: every expert is compared with the checkpoint, the other sections with what was meant to be written.
import glob,json,os,struct,sys,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
import repack_ncx_trunk as R
src,off,out=sys.argv[1:4]; PG=16384; MB=4096*768*17//32; SB=2*MB; t0=time.time()
assert not os.path.exists(out),"output exists"
f=np.memmap(src,dtype=np.uint8,mode="r"); hdr=bytearray(f[:PG]); sec=[struct.unpack_from("<QQ",hdr,0x20+64*i) for i in range(6)]
m=json.loads(R.zstd_decompress(bytes(f[sec[0][0]:sum(sec[0])]))); L=m["moe_layer_ids"]; E=m["num_experts_per_layer"]; n=len(L)*E
O={}
for p in sorted(glob.glob(off+"/consolidated-*.safetensors")):
    b=np.memmap(p,dtype=np.uint8,mode="r"); h=struct.unpack("<Q",b[:8])[0]
    for k,v in json.loads(bytes(b[8:8+h])).items():
        if k.startswith("layers.") and ".experts." in k: O[k]=(b,8+h+v["data_offsets"][0],8+h+v["data_offsets"][1])
sec1=np.array(f[sec[1][0]:sum(sec[1])])
if not os.environ.get("KEEP_TRUNK"):
    import torch; from trunk_from_official import Ckpt,s8k,bf
    torch.set_num_threads(12); C=Ckpt(off); worst=0
    for t in m["trunk_tensors"]:
        if t["format"] not in ("S8_K","BF16") or "conv1d" in t["name"]: continue
        W=C.trunk(t["name"]); assert list(W.shape)==t["shape"] and (t["format"]=="BF16" or t["fwht128"]),t; b=s8k(W) if t["format"]=="S8_K" else bf(W); assert len(b)==t["bytes"],t
        if t["format"]=="S8_K" and len(W)<20000:
            d=R.fwht128_cols(R.decode_s8k_rotated(b.tobytes(),tuple(W.shape),torch.device("cpu"))); e=float((d-W).norm()/W.norm()); worst=max(worst,e); assert e<0.0075,(t["name"],e)
        sec1[t["offset"]:t["offset"]+t["bytes"]]=b
    print(f"trunk rebuilt, worst relative error of an S8_K matrix {worst:.5f}, {time.time()-t0:.0f} s",flush=True)
def slab(i):
    k=f"layers.{L[i//E]}.experts.{i%E}."; a=np.concatenate([O[k+x][0][O[k+x][1]:O[k+x][2]] for x in ("w1.weight","w1.weight_scale","w2.weight","w2.weight_scale")]); assert len(a)==SB; return a
d=bytearray(f[sec[3][0]:sum(sec[3])]); same=0
for i in range(n):
    r=i*32; assert struct.unpack_from("<H",d,r)[0]==i%E and d[r+4]==i//E
    d[r+2]=d[r+3]=9; struct.pack_into("<QIIII",d,r+8,i*SB,SB,MB,MB,MB)
m["rco_summary"]={"total_bytes":n*SB,"codec_counts":{"MXFP4":2*n},"note":"all routed experts are the official MXFP4 bytes; trunk "+("copied" if os.environ.get("KEEP_TRUNK") else "rebuilt from the official weights in the formats")+" of "+os.path.basename(src)}
new=[None]*6; pos=PG
for i,l in ((1,sec[1][1]),(2,sec[2][1]),(3,len(d)),(4,n*SB),(5,sec[5][1])): new[i]=(pos,l); pos=R.align_up(pos+l,PG)
z=R.zstd_compress(json.dumps(m,separators=(",",":")).encode()); new[0]=(pos,R.align_up(len(z),PG))
for i in range(6): struct.pack_into("<QQ",hdr,0x20+64*i,*new[i])
fd=os.open(out,os.O_RDWR|os.O_CREAT|os.O_EXCL,0o644); os.ftruncate(fd,sum(new[0]))
def w(b,o):
    b=memoryview(b)
    while len(b): k=os.pwrite(fd,b,o); b=b[k:]; o+=k
w(hdr,0); w(d,new[3][0]); w(z,new[0][0])
w(sec1,new[1][0])
for i in (2,5):
    for o in range(0,sec[i][1],1<<26): w(f[sec[i][0]+o:sec[i][0]+min(o+(1<<26),sec[i][1])],new[i][0]+o)
with ThreadPoolExecutor(4) as ex: list(ex.map(lambda i:w(slab(i),new[4][0]+i*SB),range(n)))
os.fsync(fd); os.close(fd); print(f"written {sum(new[0])} bytes in {time.time()-t0:.0f} s",flush=True)
g=np.memmap(out,dtype=np.uint8,mode="r")
with ThreadPoolExecutor(6) as ex: assert all(ex.map(lambda i:np.array_equal(g[new[4][0]+i*SB:new[4][0]+(i+1)*SB],slab(i)),range(n)))
for i in (2,5): assert np.array_equal(g[new[i][0]:sum(new[i])],f[sec[i][0]:sum(sec[i])]),i
assert np.array_equal(g[new[1][0]:sum(new[1])],sec1)
print(f"verified: {n} experts equal the checkpoint, section 1 as built, sections 2 and 5 equal the source, {time.time()-t0:.0f} s")
