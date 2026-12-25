"""R24-A paired training with no test-target access in model()."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
from datetime import datetime,timezone
import time,hashlib,json,math,sys
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
P=Path(__file__).resolve().parent
E=P/"evidence"
SEEDS=(122411,122412)
ARMS=("Reset","Fixed","Adaptive","Dynamic","Kernel")
A=.36
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze():
    return {n:sha(P/n) for n in ["PROTOCOL.md","THEORY.md","run.py","audit.py","preflight.py"]}
def require(ok,msg):
    if not ok:raise ValueError(msg)
def write(name,obj):
    with (E/name).open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
def now():return datetime.now(timezone.utc).isoformat()
def batch(seed,n,offset,size):
    r=np.random.default_rng(seed*100000+n*1000+offset)
    K=r.normal(size=(size,n,4))
    q=r.normal(size=(size,32,4))
    w=r.normal(size=(size,4,8))/2
    u=r.normal(size=(size,4,1))/2
    y=np.abs((K@u).squeeze(-1)+.3*r.normal(size=(size,n)))
    data=tuple(torch.from_numpy(a) for a in (K,y,q,w))
    if offset==300:return data,None
    target=abs((q@u).squeeze(-1)+.3*r.normal(size=(size,32)))
    return data,torch.from_numpy(target)
def params(arm):
    return torch.zeros(dict(Reset=2,Fixed=3,Adaptive=38,Dynamic=38,Kernel=3)[arm],requires_grad=True)
def fold(m,sd):
    return sd*math.sqrt(2/math.pi)*torch.exp(-.5*(m/sd)**2)+m*torch.erf(m/(math.sqrt(2)*sd))
def model(arm,p,K,y,Q,w,activity=False):
    if arm=="Kernel":
        mu=torch.exp(p[0].clamp(-6,6))
        G=(K@K.mT/4).square()+1
        d=torch.linalg.solve(G+mu*torch.eye(y.shape[-1]),(y.square()-.09).unsqueeze(-1))
        s=(((Q@K.mT/4).square()+1)@d).squeeze(-1)
        m=s.clamp_min(1e-14).sqrt()
        return p[1].clamp(-4,4).exp()*fold(m,.3)+p[2],None
    L,V=torch.linalg.eigh(K.mT@K)
    K=K@V
    Q=Q@V
    w=V.mT@w
    y=y[:,:,None]
    power=y.square().mean(1,keepdim=True)+1e-8
    prev=power
    h=0.
    temperature=.09*p[0].clamp(-4,4).exp()
    for j in range(12):
        z=K@w
        a=z-h
        t=y*torch.tanh(y*a/temperature)
        alpha=A
        if arm in ("Dynamic","Adaptive"):
            rss=(y-z.abs()).square().mean(1,keepdim=True)+1e-8
            b,d,f=p[2+3*j:5+3*j]
            logit=(b+d*torch.log(rss/power)+f*torch.log(rss/prev)).clamp(-6,6)
            prev=rss
            if arm=="Dynamic":alpha=A*logit.exp()
        if arm in ("Fixed","Adaptive"):
            if arm=="Fixed":logit=p[2].clamp(-6,6)
            gamma=.5*torch.sigmoid(logit)
            if activity:
                rho=2*gamma/(1-gamma)
                v=(2-rho)/(rho*rho)
                s=(1-gamma)*t+gamma*a
                h=(h+s-z)/(1+rho*v)
                t=s+h
            else:
                h=gamma*(t-a)
        w=(K.mT@t)/(L[:,:,None]+alpha)
    err=(K@w).abs()-y
    sd=.3*(1+(Q.square()/(L[:,None,:]+A)).sum(-1,keepdim=True)).sqrt()
    f=fold(Q@w,sd)
    weights=torch.softmax(-p[1].clamp(-4,4).exp()*err.square().sum(1)/.18,dim=-1)
    return (f*weights[:,None,:]).sum(-1),K@w
def train():
    pre=json.loads((E/"preflight.json").read_bytes())
    require(pre["sources"]==freeze(),"preflight drift")
    d=E/"fit"
    d.mkdir(exist_ok=False)
    manifest={}
    for n in (8,12):
        for seed in SEEDS:
            data=[batch(seed,n,i,32) for i in range(96)]
            va,tv=batch(seed,n,200,64)
            states={}
            for arm in ARMS:
                p=params(arm)
                opt=torch.optim.Adam([p],lr=.025)
                grads=[]
                t0=time.perf_counter()
                for i,(x,t) in enumerate(data,1):
                    opt.zero_grad()
                    pred,_=model(arm,p,*x)
                    loss=(pred-t).square().mean()
                    loss.backward()
                    grads.append(float(p.grad.norm()))
                    require(np.isfinite(grads[-1]),(seed,n,arm,i))
                    opt.step()
                    if i%24==0:
                        states[arm+"_"+str(i)]=p.detach().numpy().copy()
                elapsed=time.perf_counter()-t0
                with torch.no_grad():
                    val=[float((model(arm,torch.tensor(states[arm+"_"+str(i)]),*va)[0]-tv).square().mean()) for i in (24,48,72,96)]
                states[arm+"_select"]=np.array(val)
                states[arm+"_grads"]=np.array(grads)
                states[arm+"_sec"]=np.array(elapsed)
            f=d/f"{n}_{seed}.npz"
            np.savez(f,**states)
            manifest[f.name]=sha(f)
            print("locked",n,seed,flush=True)
    write("locked.json",dict(utc=now(),sha=manifest,sources=freeze(),torch=torch.__version__,
         preflight=sha(E/"preflight.json")))
@torch.no_grad()
def predict():
    meta=json.loads((E/"locked.json").read_bytes())
    require(meta["sources"]==freeze(),"training drift")
    d=E/"predictions"
    d.mkdir(exist_ok=False)
    preds={}
    for n in (8,12):
        for seed in SEEDS:
            f=E/"fit"/f"{n}_{seed}.npz"
            require(sha(f)==meta["sha"][f.name],"checkpoint")
            X,_=batch(seed,n,300,128)
            result={}
            with np.load(f) as state:
                for arm in ARMS:
                    step=24*(1+int(state[arm+"_select"].argmin()))
                    p=torch.tensor(state[arm+"_"+str(step)])
                    model(arm,p,*X)
                    times=[]
                    for _ in range(5):
                        t=time.perf_counter()
                        v,z=model(arm,p,*X)
                        times.append((time.perf_counter()-t)*1e3/128)
                    result[arm+"_ms"]=np.array(times)
                    result[arm]=v.numpy()
                    if z is not None:result[arm+"_support"]=z.numpy()
                    if arm=="Adaptive":
                        va,za=model(arm,p,*X,activity=True)
                        result["activity"]=va.numpy()
                        result["activity_support"]=za.numpy()
            require(all(np.isfinite(x).all() for x in result.values()),"nonfinite")
            np.savez_compressed(d/f.name,**result)
            preds[f.name]=sha(d/f.name)
    write("sealed.json",dict(utc=now(),lock=sha(E/"locked.json"),sha=preds))
if __name__=="__main__":
    train()
    predict()
