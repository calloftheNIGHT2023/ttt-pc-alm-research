"""CPU-only controlled observation-scale study. Solver interface excludes teacher and answer."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib, json, time, itertools, sys, platform
from datetime import datetime,timezone
import numpy as np
from scipy.special import ndtr, erfcx

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
OUT=ROOT/"evidence"
MU=.001
D=12
B=96
R=8
SEEDS=(122301,122302)
EST=("raw","df","cross","high")
READ=("fold","clip","abs")
LAWS=("inner","outer")
FEATS=("gaussian","resnet")
TEST=REPO/"results/cv_pretrained_20261218_fp32/test_features/projected.pt"
CHECK="b30e79fd1e85a63cf6ed0bce7ad23121b2d6116ac4ff6f82a46dcd0756b72a4b"
NATIVE=REPO/"work/lifted_credit/exp_requirements.py"
def now():
    return datetime.now(timezone.utc).isoformat()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
def require(condition,msg):
    if not condition:
        raise ValueError(msg)
def source():
    return {f:sha(ROOT/f) for f in ["PROTOCOL.md","THEORY.md","study.py","preflight.py","score.py"]}
def projected():
    require(sha(TEST)==CHECK,"feature hash")
    import torch
    torch.set_num_threads(1)
    a=torch.load(TEST,weights_only=True,map_location="cpu")["white"][:,:D].double().numpy()
    require(a.shape==(10000,D) and np.isfinite(a).all(),"feature shape")
    return a
def inputs(feat,seed,bank):
    # Independent RNG streams for each source. The two support lengths use a common prefix.
    gs=[np.random.default_rng(seed*100+i) for i in range(6)]
    theta=gs[0].normal(size=(B,D))
    theta/=np.linalg.norm(theta,axis=1,keepdims=True)
    starts=gs[1].normal(size=(B,D,R))/np.sqrt(D)
    noise=gs[2].normal(size=(B,320))
    if feat=="gaussian":
        x=gs[3].normal(size=(B,320,D))
    else:
        ids=np.stack([gs[4].choice(len(bank),320,replace=False) for _ in range(B)])
        x=bank[ids]
    return x,theta,noise,starts
def tag(feat,seed,n,sd,law):
    return f"{feat}_{seed}_{n}_{int(sd*10)}_{law}"
def cells():
    return itertools.product(FEATS,SEEDS,(72,192),(.2,.5),LAWS)
def rms(z):
    return (z*z).mean(axis=1)
def op(K):
    kt=K.swapaxes(1,2)
    return np.linalg.solve(kt@K+MU*np.eye(K.shape[-1]),kt)
def pilot(K,Y,W,carry=True,steps=48):
    T=op(K)
    l=np.zeros((len(K),K.shape[1],W.shape[2]))
    y=Y[:,:,None]
    for _ in range(steps):
        z=K@W
        if carry:
            a=z-l
            s=(2*np.where(a>=0,y,-y)+a)/3
            l=(l+s-z)/1.1
            W=T@(s+l)
        else:
            W=T@np.where(z>=0,y,-y)
    cost=rms(abs(K@W)-y)
    pick=cost.argmin(axis=1)
    return W[np.arange(len(K)),:,pick],pick,W
def fit_cross(K,y,w,high):
    n=K.shape[1]
    z=(K@w[:,:,None])[:,:,0]
    idx=np.argsort(-abs(z),axis=1,kind="stable")[:,:(n//2 if high else n)]
    i=np.arange(len(y))[:,None]
    k=K[i,idx]
    b=np.where(z[i,idx]>=0,1.,-1.)
    t=b*y[i,idx]
    u,s,v=np.linalg.svd(k,full_matrices=False)
    require((s[:,-1]>s[:,0]*1e-12).all(),"rank deficiency")
    r=t[:,:,None]-u@(u.swapaxes(1,2)@t[:,:,None])
    return (r*r).sum(axis=(1,2))/(k.shape[1]-D)
def inverse(y,z,var,law):
    # z [task,site,estimator], var [task,1,estimator]
    if law=="inner":
        return y*np.tanh(y*z/var)
    a=abs(z)
    sd=np.sqrt(var)
    tail=a-sd*np.sqrt(2/np.pi)/erfcx(a/(sd*np.sqrt(2)))
    return np.where(z>=0,1.,-1.)*np.where(y>0,y,tail)
def read(z,sd):
    a=abs(z)
    r=a/sd
    g=a*ndtr(r)+sd*np.exp(-r*r/2)/np.sqrt(2*np.pi)
    return np.stack([2*g-a,g,a],axis=-1)
def solve(K,y,q,starts):
    tm=time.perf_counter
    tt=tm()
    w,p,_=pilot(K,y,starts)
    raw=rms(y-abs((K@w[:,:,None])[:,:,0]))
    T=op(K)
    df=np.einsum("bnd,bdn->b",K,T)
    full=tm()-tt
    tt=tm()
    sub=[]
    n=K.shape[1]
    for tr,te in [(slice(None,n//2),slice(n//2,None)),(slice(n//2,None),slice(None,n//2))]:
        wh,_,_=pilot(K[:,tr],y[:,tr],starts)
        sub.append(wh)
    halves=tm()-tt
    tt=tm()
    a,b=sub
    lo=slice(None,n//2)
    hi=slice(n//2,None)
    cross=[(fit_cross(K[:,hi],y[:,hi],a,h)+fit_cross(K[:,lo],y[:,lo],b,h))/2 for h in (False,True)]
    v=np.stack([raw,raw*n/(n-df),*cross],axis=-1)
    estimate=tm()-tt
    tt=tm()
    answers=[]
    for law in LAWS:
        W=w[:,:,None]
        var=np.maximum(v[:,None,:],1e-8)
        for _ in range(16):
            W=T@inverse(y[:,:,None],K@W,var,law)
        answers.append(read(q@W,np.sqrt(var)))
    pred=np.stack(answers,axis=3)
    refine=tm()-tt
    tt=tm()
    plain,_,_=pilot(K,y,starts,False)
    alt=tm()-tt
    tt=tm()
    G=(K@K.swapaxes(1,2)/D)**2+1
    weight=np.linalg.solve(G+.1*np.eye(n),(y*y)[:,:,None])
    kernel=np.sqrt(np.maximum(0,(((q@K.swapaxes(1,2)/D)**2+1)@weight)[:,:,0]))
    kt=tm()-tt
    baseline=np.stack([abs((q@w[:,:,None])[:,:,0]),abs((q@plain[:,:,None])[:,:,0]),kernel],-1)
    return dict(pred=pred,base=baseline,var=v,half=np.stack(sub,1),w=w,pick=p,
                route=(y==0).any(axis=1).astype(int),times=np.array([full,halves,estimate,refine,alt,kt]))
def run():
    meta=json.loads((OUT/"preflight.json").read_bytes())
    require(meta["source"]==source() and meta["passed"],"preflight mismatch")
    folder=OUT/"predictions"
    folder.mkdir(exist_ok=False)
    manifest={}
    for feat,seed in itertools.product(FEATS,SEEDS):
        bank=projected() if feat=="resnet" else None
        x,theta,noise,w=inputs(feat,seed,bank)
        for n,sd,law in itertools.product((72,192),(.2,.5),LAWS):
            name=tag(feat,seed,n,sd,law)
            k,q=x[:,:n],x[:,192:]
            m=np.einsum("bnd,bd->bn",k,theta)
            e=sd*noise[:,:n]
            y=abs(m+e) if law=="inner" else np.maximum(0,abs(m)+e)
            records=solve(k,y,q,w)
            require(all(np.isfinite(x).all() for x in records.values()),name)
            f=folder/(name+".npz")
            np.savez_compressed(f,**records)
            manifest[name]=sha(f)
            print(name,round(sum(records["times"]),3),flush=True)
    write(OUT/"sealed.json",dict(utc=now(),kernels=source(),input_hash=CHECK,
          preflight=sha(OUT/"preflight.json"),files=manifest))
if __name__=="__main__":
    run()
