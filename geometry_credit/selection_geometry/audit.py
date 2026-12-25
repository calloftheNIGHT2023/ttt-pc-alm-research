"""Independent replay from the frozen pair differences. No torch or raw base required."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
import numpy as np
import json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
E=P/"evidence"
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(k):return json.loads((E/(k+".json")).read_bytes())
def need(x):
    if not x:raise ValueError("integrity")
def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-9,equal_nan=False)
    return float(np.max(abs(a-b)))
def predict(data,sp,train,val):
    x=data["K"][:,:,:12]
    if sp=="replace":x=np.concatenate((x[:,:,:6],data["K"][:,:,12:]),-1)
    m=np.array([2.]*6+[.5]*6) if sp=="metric" else np.ones(12)
    k=x[:,train]
    t=x[:,val]
    y=data["Y"][:,train]
    kt=k.transpose(0,2,1)
    # Work in original coordinates and original amplitude units.
    op=np.linalg.inv(kt@k+np.diag(8/m**2))@kt
    w=data["W"]*np.sqrt(np.mean(y*y,1))[:,None,None]
    h=np.zeros((*y.shape,8))
    for i in range(24):
        a=k@w-h
        residual=np.where(a>=0,y[:,:,None],-y[:,:,None])-a
        h=residual*(2/3/1.1)
        w=op@(a+residual*(2/3)+h)
    loss=np.mean((abs(k@w)-y[:,:,None])**2,axis=1)
    pred=(t@w)[np.arange(len(y)),:,loss.argmin(1)]
    G=1+((k*m**2)@kt/12)**2
    cross=1+((t*m**2)@kt/12)**2
    kernel=cross@np.linalg.inv(G+np.eye(len(train)))@y[:,:,None]
    return np.stack((abs(pred),kernel[:,:,0].clip(min=0)),axis=-1)
def paired(z):
    idx=np.random.default_rng(122569).integers(64,size=(2,5000,64))
    ci=np.quantile(z[np.arange(2)[:,None,None],idx].mean((0,2)),[.025,.975])
    return dict(mean=float(z.mean()),ci=ci.tolist(),streams=z.mean(1).tolist(),passes=bool(min(z.mean(1))>0 and ci[0]>0))
def audit():
    pre,lock,seal,score=map(load,["preflight","locks","sealed","scored"])
    for p,h in pre["code"].items():
        if p!="exp_requirements.py":need(h==sha(P/p))
    for k,h in [("preflight.json",lock["pre"]),("locks.json",seal["lock"]),("sealed.json",score["sealed"]),
                ("answers.npz",score["targets"])]:need(h==sha(E/k))
    need(all(seal["pieces"][k]==v for k,v in lock["pieces"].items()))
    result={"score":sha(E/"scored.json")}
    answers=np.load(E/"answers.npz")
    for domain in ("words","molecules","images"):
        maxerr=0.
        allscores={}
        devset=set()
        for seed in [122560,122561,122562]:
            key=f"{domain}_{seed}"
            f=E/"fits"/(key+".npz")
            need(sha(f)==seal["pieces"][f.name])
            with np.load(f) as z:data=dict(z)
            need(all(len(np.unique(i))==192 for i in data["idx"]))
            if seed==122560:devset.update(data["idx"].ravel())
            else:need("answer" not in data and devset.isdisjoint(data["idx"].ravel()))
            y=data["Y"]
            target=data["answer"] if seed==122560 else answers[key]
            scale=np.mean(y*y,1)
            def risk(a):return np.mean((target-a)**2,axis=1)/scale
            for sp in ["base","metric","restore","replace"]:
                full=predict(data,sp,np.arange(64),np.arange(64,96))
                chunks=[]
                for i in np.array_split(np.arange(64),4):
                    chunks.append(predict(data,sp,np.setdiff1d(np.arange(64),i),i))
                cv=np.concatenate(chunks,1)
                def field(k):return data[sp+"_"+k]
                for a,b in [(full,field("members")),(cv,field("oof"))]:
                    maxerr=max(maxerr,close(a,b))
                a,b=full.transpose(2,0,1)
                which=np.argmin(np.sum((cv-y[:,:,None])**2,axis=1),axis=1)
                np.testing.assert_array_equal(which,1-field("choice"))
                gap=cv[:,:,0]-cv[:,:,1]
                den=(gap**2).sum(1)
                wt=np.divide(((y-cv[:,:,1])*gap).sum(1),den,out=np.ones_like(den),where=den>0).clip(0,1)
                close(wt,field("mix"))
                chosen=np.where(which[:,None]==0,a,b)
                avg=(a+b)/2
                mix=wt[:,None]*a+(1-wt[:,None])*b
                close(np.stack((chosen,avg,mix),2),field("pred"))
                if sp=="restore":
                    for k in ("members","oof","choice","mix","pred"):close(field(k),data["base_"+k])
                fixed=lock["picks"][domain][sp]
                if seed==122560:
                    need(fixed==np.argmin([risk(a).mean(),risk(b).mean()]))
                    continue
                g=risk(b)-risk(a)
                correct=(.5-which)*g
                diversity=np.mean((a-b)**2,1)/scale/4
                close(risk(avg)-risk(chosen),correct-diversity)
                baseline=[a,b][fixed]
                close(risk(baseline)-risk(chosen),(fixed-which)*g)
                times=field("ms")
                diff=np.mean((full-data["base_members"])**2,1)/scale[:,None]
                row=dict(A=risk(a),B=risk(b),constant=risk(y.mean(1,keepdims=True)),fixed=risk(baseline),
                  select=risk(chosen),average=risk(avg),blend=risk(mix),chooseA=1.-which,weight=wt,
                  alignment=correct,diversity=diversity,driftA=diff[:,0],driftB=diff[:,1],
                  flip=abs(1-which-data["base_choice"]),time=times,ms10=times.sum(),ms1=times[fixed*2+1])
                allscores.setdefault(sp,[]).append(row)
        result[domain]=dict(replay=maxerr)
        for sp,rows in allscores.items():
            s={k:np.stack([r[k] for r in rows]) for k in rows[0]}
            if sp=="metric":need(s["driftA"].mean()>0 and s["driftB"].mean()>0)
            result[domain][sp]=dict(fixed=lock["picks"][domain][sp],
                means={k:float(x.mean()) for k,x in s.items() if k!="time"},
                times=s["time"].mean(0).tolist(),contrasts={k:paired(s[k]-s["select"]) for k in ["fixed","average","blend"]})
        print(domain,maxerr,result[domain]["base"]["means"])
    if (E/"audit.json").exists():
        def check(x,y):
            if isinstance(x,dict):
                need(x.keys()==y.keys())
                for k in x:check(x[k],y[k])
            elif isinstance(x,(str,bool)):need(x==y)
            else:close(np.asarray(x),np.asarray(y))
        check(result,load("audit"))
    else:
        with (E/"audit.json").open("x") as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
if __name__=="__main__":audit()
