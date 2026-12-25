"""R56-A. No access to query attributes in the solver or the router."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import numpy as np
import hashlib,json,sys,time,io,runpy,tempfile,csv
from datetime import datetime,timezone
import torch,pyarrow as pa
from PIL import Image
from safetensors import safe_open
torch.set_num_threads(1)
P=Path(__file__).resolve().parent
E=P/"evidence"
R=P.parents[1]
BASE=Path(os.environ.get("BASE_DATA",Path.home()/"Documents/ChatGPT/TTT&PCALM"))
D=BASE/"local_rebuilt_bases_453"
CV=R/"results/cv_pretrained_20261218_fp32"
NATIVE=R/"work/lifted_credit/exp_requirements.py"
domains=("words","molecules","images")
spaces=("base","metric","restore","replace")
hashes={}
def utc():return datetime.now(timezone.utc).isoformat()
def need(ok,msg="failed check"):
    if not ok:raise ValueError(msg)
def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as s:
        for b in iter(lambda:s.read(1024**2),b""):h.update(b)
    return h.hexdigest()
def log(f):
    hashes[f.name]=sha(f)
    return f
def save(f,data):
    with (E/f).open("x",encoding="utf8") as s:json.dump(data,s,indent=2,sort_keys=True,allow_nan=False)
def freeze():
    return {f.name:sha(f) for f in [P/"THEORY.md",P/"PROTOCOL.md",P/"study.py",P/"audit.py",NATIVE]}
def source(root,name):
    a=list(root.rglob(name))
    need(len(a)==1,(root,name,len(a)))
    return log(a[0])
def loadpt(f):return torch.load(log(f),map_location="cpu",weights_only=True)
def pca(x,t):
    mean=x.mean(0)
    L,V=np.linalg.eigh(np.cov(x,rowvar=False))
    basis=V[:,::-1][:,:18]/np.sqrt(L[::-1][:18])
    return (x-mean)@basis,(t-mean)@basis
def words():
    d=D/"hf_cache"
    tbl=pa.ipc.open_stream(str(source(d,"*train.arrow"))).read_all()
    v=json.loads(source(d,"whitespacetokenizer_config.json").read_bytes())
    lookup={w:i for i,w in enumerate(v["vocab"])}
    skip=set(v["stop_words"])
    dev,test={},{}
    for name,x,y in zip(*[tbl[k].to_pylist() for k in ("Word","Familiarity","Meaningfulness: Pavio Norms")]):
        w=str(name).strip().lower()
        if len(w)<2 or not w.isalpha() or w in skip or w not in lookup:continue
        for u,a in ((dev,x),(test,y)):
            if (a or 0)>0:u.setdefault(lookup[w],a)
    with safe_open(str(source(d,"model.safetensors")),framework="numpy") as f:
        emb=f.get_tensor("emb_layer.weight")
        need(emb.shape==(len(lookup),300))
        ids=[sorted(dev.keys()-test.keys()),sorted(test)]
        x,t=pca(*[emb[j].astype(float) for j in ids])
    return [(a,np.array([val[i] for i in row],float),np.array(row)) for a,row,val in zip((x,t),ids,(dev,test))]
def molecules():
    z=np.load(log(D/"features/graph_rebuilt.npz"))
    split=loadpt(D/"checkpoints/gine_seed0.pt")
    tr=split["train_indices"].numpy()
    F=z["E"].astype(float)
    te=np.setdiff1d(np.arange(len(F)),tr)
    need(len(np.unique(tr))==110000 and len(te)==20831 and split["epoch"] in (7,8))
    ignore={int(x.split()[0]) for x in source(D/"data","uncharacterized.txt").read_text().splitlines()
            if x.split() and x.split()[0].isdigit()}
    need(len(ignore)==3054,len(ignore))
    with source(D/"data","gdb9.sdf.csv").open() as f:
        alpha=np.array([float(row["alpha"]) for row in csv.DictReader(f) if int(row["mol_id"][4:]) not in ignore])
    np.testing.assert_allclose(((alpha-alpha.mean())/alpha.std()).clip(-6,6),z["A"][:,1],atol=2e-5)
    # Only the raw coordinates needed for the out-of-pretraining rows are decoded.
    keep=set(te.tolist())
    vals=[]
    row=0
    with source(D/"data","gdb9.sdf").open() as f:
        for j,ln in enumerate(f,1):
            need(ln.strip()==f"gdb_{j}",(j,ln))
            next(f);next(f)
            atoms=int(next(f)[:3])
            if j not in ignore:
                if row in keep:
                    xyz=np.array([[float(t) for t in next(f).split()[:3]] for _ in range(atoms)])
                    vals.append(np.linalg.norm(xyz[:,None]-xyz,axis=2).max())
                row+=1
            for ln in f:
                if ln.startswith("$$$$"):break
    need(row==130831 and len(vals)==len(te))
    x,t=pca(F[tr],F[te])
    return [(x,alpha[tr],tr),(t,np.array(vals),te)]
def images():
    out=[]
    for i,sp in enumerate(("train","test")):
        obj=loadpt(CV/("test_features" if i else "features")/"projected.pt")
        hashes[sp+"_projected.pt"]=hashes.pop("projected.pt")
        tbl=pa.ipc.open_stream(str(source(BASE/"cdp_review/dataset_cache",f"cifar10-{sp}.arrow"))).read_all()
        np.testing.assert_array_equal(tbl["label"].to_numpy(),obj["labels"].numpy())
        n=10000 if i else 40000
        X=obj["white"][:n,:18].double().numpy()
        def val(item):
            a=np.asarray(Image.open(io.BytesIO(item.as_py()["bytes"])).convert("RGB"),dtype=float)
            if i:return a.mean((0,1))@np.array([.299,.587,.114])
            return np.ptp(a,axis=2).mean()
        out.append((X,np.array([val(img) for img in tbl["img"][:n]]),np.arange(n)+50000*i))
    return out
def make(d):
    dev,test=globals()[d]()
    need(not np.intersect1d(dev[2],test[2]).size)
    for x,y,i in (dev,test):
        need(len(x)==len(y)==len(i) and x.shape[1]==18 and len(i)>=192 and np.isfinite(x).all() and np.isfinite(y).all())
    return dev,test
def episodes(bank,seed,j):
    x,y,ix=bank
    gen=np.random.default_rng(seed*10+j)
    i=np.stack([gen.choice(len(x),size=(96,2),replace=False) for _ in range(64)])
    a,b=i.transpose(2,0,1)
    return dict(K=(x[a]-x[b])/np.sqrt(2),idx=ix[i],W=gen.normal(size=(64,12,8))/np.sqrt(12),
                Y=abs(y[a[:,:64]]-y[b[:,:64]])),(a[:,64:],b[:,64:])
def fit(k,y,t,w,member,scale):
    ynorm=np.sqrt(np.mean(y*y,axis=1,keepdims=True))
    Y=y/ynorm
    if member:
        a=k/scale
        G=a@a.transpose(0,2,1)
        beta=np.linalg.solve(1+(G/12)**2+np.eye(len(G[0])),Y[:,:,None])
        pred=((1+((t/scale@a.transpose(0,2,1))/12)**2)@beta)[:,:,0].clip(min=0)
    else:
        kt=k.transpose(0,2,1)
        op=np.linalg.solve(kt@k+8*np.diag(scale**2),kt)
        h=0
        for _ in range(24):
            z=k@w
            a=z-h
            s=(a+2*np.where(a>=0,Y[:,:,None],-Y[:,:,None]))/3
            h=(h+s-z)/1.1
            w=op@(s+h)
        pick=((abs(k@w)-Y[:,:,None])**2).sum(1).argmin(1)
        pred=abs(t@w)[np.arange(len(y)),:,pick]
    return pred*ynorm
def blend(oof,members,y):
    d=oof[:,:,0]-oof[:,:,1]
    v=(d*d).sum(1)
    a=(d*(y-oof[:,:,1])).sum(1)
    choose=(2*a>=v).astype(float)
    mix=np.divide(a,v,out=np.ones_like(a),where=v>0).clip(0,1)
    pred=members[:,:,1,None]+(members[:,:,0,None]-members[:,:,1,None])*np.column_stack((choose,.5+choose*0,mix))[:,None,:]
    return choose,mix,pred
def predict(data,sp):
    K,Y,W=data["K"],data["Y"],data["W"]
    s=np.array([2.]*6+[.5]*6)
    if sp=="replace":K=K[:,:,list(range(6))+list(range(12,18))]
    else:K=K[:,:,:12]
    if sp in ("metric","restore"):K=K*s;W=W/s[:,None]
    r=s if sp=="restore" else np.ones(12)
    profiles=[]
    out,members=np.zeros((64,64,2)),[]
    for member in range(2):
        start=time.perf_counter()
        for f in range(4):
            i=slice(16*f,16*(f+1))
            j=np.delete(np.arange(64),i)
            out[:,i,member]=fit(K[:,j],Y[:,j],K[:,i],W,member,r)
        mid=time.perf_counter()
        members.append(fit(K[:,:64],Y,K[:,64:],W,member,r))
        end=time.perf_counter()
        profiles.extend([mid-start,end-mid])
    m=np.stack(members,2)
    start=time.perf_counter()
    choice,mix,pred=blend(out,m,Y)
    profiles.append(time.perf_counter()-start)
    return dict(oof=out,members=m,choice=choice,mix=mix,pred=pred,ms=np.array(profiles)*1000/64)
def preflight():
    need(sha(P/"PROTOCOL.md")=="893eba5936ccd13fc5d911735a0d504f27093a4c794653ef4e6451101b623c46")
    need(sha(P/"THEORY.md")=="70e1eb73c9b71d47c8bfa73ca93756e8335ed1d1d20018844e0ccfea20fba291")
    need(sha(NATIVE)=="4f03b14a8cff2682b5cafd7b6b6784cc2cb11d91f9a59a33ffc5da1655dc5c94")
    prev=sys.argv
    with tempfile.TemporaryDirectory() as td:
        sys.argv=[str(NATIVE),"--device","cpu","--exps","kernel_only","--out",str(Path(td)/"noop")]
        try:lib=runpy.run_path(str(NATIVE))
        finally:sys.argv=prev
    g=np.random.default_rng(122559)
    data=dict(K=g.normal(size=(64,96,18)),W=g.normal(size=(64,12,8))*.2,Y=abs(g.normal(size=(64,64))))
    z=predict(data,"base")
    dx=predict(data,"restore")
    y=data["Y"]
    K,Y,W=[torch.from_numpy(x) for x in (data["K"][:,:,:12],y/np.sqrt((y*y).mean(1,keepdims=True)),data["W"])]
    w=torch.stack([lib["alm"](K[:,:64],Y,W[:,:,j],24,mu=8.,v=.1) for j in range(8)],-1)
    idx=((abs(K[:,:64]@w)-Y[:,:,None])**2).sum(1).argmin(1)
    xx=abs(K[:,64:]@w)[torch.arange(64),:,idx].numpy()*np.sqrt((y*y).mean(1,keepdims=True))
    err=np.max(abs(xx-z["members"][:,:,0]))
    need(err<1e-8,err)
    for key in ("members","choice","pred","oof"):np.testing.assert_allclose(dx[key],z[key],atol=1e-9)
    np.testing.assert_array_equal(z["choice"],np.argmin(np.sum((z["oof"]-y[:,:,None])**2,axis=1),axis=1)==0)
    print("native",err,flush=True)
    banks={d:make(d) for d in domains}
    E.mkdir(exist_ok=True)
    save("preflight.json",dict(utc=utc(),native_error=float(err),inputs=hashes,code=freeze(),
        sizes={d:[len(x) for x,_,_ in banks[d]] for d in domains}))
    return banks
def run(banks):
    fits=E/"fits"
    fits.mkdir(exist_ok=False)
    pieces={}
    def produce(seed):
        for j,d in enumerate(domains):
            bank=banks[d][int(seed!=122560)]
            inputs,query=episodes(bank,seed,j)
            result=dict(**inputs)
            for sp in spaces:
                result.update({sp+"_"+k:v for k,v in predict(inputs,sp).items()})
            if seed==122560:
                a,b=query
                result["answer"]=abs(bank[1][a]-bank[1][b])
            need(all(np.isfinite(x).all() for x in result.values()))
            f=fits/f"{d}_{seed}.npz"
            with f.open("xb") as s:np.savez_compressed(s,**result)
            pieces[f.name]=sha(f)
            print("predicted",f.name,flush=True)
    produce(122560)
    locks={}
    for d in domains:
        with np.load(fits/f"{d}_122560.npz") as r:
            locks[d]={sp:int((((r[sp+"_members"]-r["answer"][:,:,None])**2).mean(1)/
               np.mean(r["Y"]**2,1,keepdims=True)).mean(0).argmin()) for sp in spaces}
    save("locks.json",dict(utc=utc(),picks=locks,pieces=pieces,pre=sha(E/"preflight.json")))
    for s in (122561,122562):produce(s)
    save("sealed.json",dict(utc=utc(),lock=sha(E/"locks.json"),pieces=pieces))
    answers={}
    for j,d in enumerate(domains):
        for s in (122561,122562):
            (_,y,_)=banks[d][1]
            _,(a,b)=episodes(banks[d][1],s,j)
            answers[f"{d}_{s}"]=abs(y[a]-y[b])
    with (E/"answers.npz").open("xb") as f:np.savez_compressed(f,**answers)
    save("scored.json",dict(utc=utc(),sealed=sha(E/"sealed.json"),targets=sha(E/"answers.npz")))
if __name__=="__main__":run(preflight())
