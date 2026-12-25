"""Score sealed predictions only. Independent linear solves, targets, CDFs and all per-task errors."""
from study import ROOT,OUT,TEST,SEEDS,B,EST,D,LAWS,FEATS,sha,source,require,write,now,tag,cells,projected
from scipy.special import erf,log_ndtr
import numpy as np
import json,math
from pathlib import Path

def latent(feat,seed,bank):
    def rng(i):return np.random.default_rng(seed*100+i)
    v=rng(0).standard_normal((96,12))
    v=v/np.sqrt((v*v).sum(-1))[:,None]
    if feat=="gaussian":
        x=rng(3).standard_normal((96,320,12))
    else:
        gen=rng(4)
        x=np.array([bank[gen.choice(10000,size=320,replace=False)] for i in range(96)])
    return x,(x@v[:,:,None]).squeeze(-1),rng(2).standard_normal((96,320)),rng(1).standard_normal((96,12,8))/np.sqrt(12)

def moments(m,sd,law):
    t=np.abs(m)
    f=sd*np.sqrt(2/np.pi)*np.exp(-.5*(t/sd)**2)+t*erf(t/(sd*np.sqrt(2)))
    if law=="inner":
        return f,m*m+sd**2-f**2
    u=.5*(1+erf(t/(sd*np.sqrt(2))))
    mean=(t+f)/2
    return mean,(m*m+sd**2)*u+t*sd*np.exp(-.5*(t/sd)**2)/np.sqrt(2*np.pi)-mean**2

def obs(m,e,law):
    if law=="inner":
        return np.abs(m+e)
    return np.clip(np.abs(m)+e,0,None)

def risk(pred,target):
    return ((pred-target.reshape(target.shape+(1,)*(pred.ndim-2)))**2).mean(axis=1)

def check(a,b,tol=1e-8):
    require(np.allclose(a,b,atol=tol,rtol=tol),("audit error",np.max(abs(a-b))))

def half_terms(K,y,m,sd,law,h,high):
    mean,V=moments(m,sd,law)
    vals=[]
    for key,side in enumerate([slice(len(y[0])//2,None),slice(None,len(y[0])//2)]):
        X=K[:,side]
        z=(X@h[:,key,:,None]).squeeze(2)
        ids=np.argsort(-abs(z),axis=1,kind="stable")
        if high:ids=ids[:,:len(y[0])//4]
        ix=np.arange(len(y))[:,None],ids
        M=X[ix]
        q,_=np.linalg.qr(M,mode="reduced")
        sg=np.where(z[ix]>=0,1.,-1.)
        def projected_norm(y0):
            t=(y0[:,side][ix]*sg)[:,:,None]
            return np.sum((t-q@(q.transpose(0,2,1)@t))**2,axis=(1,2))/(M.shape[1]-12)
        res=projected_norm(y)
        pos=projected_norm(mean)
        neg=((1-(q*q).sum(axis=2))*(V[:,side][ix]-sd**2)).sum(1)/(M.shape[1]-12)
        miss=(m[:,side][ix]*sg<0).mean(1)
        vals.append(np.stack([res,pos,neg,np.minimum(miss,1-miss)],axis=1))
    return (vals[0]+vals[1])/2

def replay(x,y,starts,record):
    # First task per cell, direct normal equations at every step instead of cached inverse.
    k=x[:len(y)]
    q=x[192:]
    a=k.T@k+.001*np.eye(D)
    w=starts.copy()
    l=np.zeros((len(y),8))
    for _ in range(48):
        z=k@w
        r=z-l
        plus=np.maximum((2*y[:,None]+r)/3,0)
        minus=np.minimum((-2*y[:,None]+r)/3,0)
        def cost(s): return (abs(s)-y[:,None])**2+(s-r)**2/2
        s=np.where(cost(plus)<=cost(minus),plus,minus)
        l=(l+s-z)/1.1
        w=np.linalg.solve(a,k.T@(s+l))
    ibest=np.argmin(((abs(k@w)-y[:,None])**2).sum(0))
    check(w[:,ibest],record["w"][0])
    for j,var in enumerate(record["var"][0]):
        sd=np.sqrt(max(var,1e-8))
        for t,law in enumerate(LAWS):
            u=w[:,ibest]
            for _ in range(16):
                z=k@u
                if t==0:
                    v=y*np.tanh(y*z/(sd**2))
                else:
                    r=abs(z)/sd
                    inv=np.exp(-r*r/2-.5*np.log(2*np.pi)-log_ndtr(-r))
                    v=np.where(z>=0,1.,-1.)*np.where(y==0,abs(z)-sd*inv,y)
                u=np.linalg.solve(a,k.T@v)
            pred=np.stack([moments(q@u,sd,k0)[0] for k0 in LAWS]+[abs(q@u)],axis=1)
            check(pred,record["pred"][0,:,j,t,:])
    u=starts.copy()
    for _ in range(48):
        u=np.linalg.solve(a,k.T@(np.where(k@u>=0,1.,-1.)*y[:,None]))
    i=np.argmin(((abs(k@u)-y[:,None])**2).sum(0))
    check(abs(q@u[:,i]),record["base"][0,:,1])
    ker=lambda a,b:1+(a@b.T/12)**2
    dual=np.linalg.solve(ker(k,k)+.1*np.eye(len(k)),y*y)
    check(np.sqrt(np.clip(ker(q,k)@dual,0,None)),record["base"][0,:,2])

def measure(features,seed,n,sd,law,x,m,e,starts,r):
    k=x[:,:n]
    y=obs(m[:,:n],sd*e[:,:n],law)
    rr=np.min(y,axis=1)==0
    check(rr.astype(int),r["route"])
    replay(x[0],y[0],starts[0],r)
    var=r["var"]
    rss=((y-abs((k@r["w"][:,:,None]).squeeze(2)))**2).sum(axis=1)
    eig=np.linalg.eigvalsh(k.transpose(0,2,1)@k)
    check(rss/n,var[:,0])
    check(rss/(n-(eig/(eig+.001)).sum(1)),var[:,1])
    terms=np.stack([half_terms(k,y,m[:,:n],sd,law,r["half"],h) for h in [False,True]],axis=1)
    check(terms[:,:,0],var[:,2:])
    answer=obs(m[:,192:],sd*e[:,192:],law)
    oracle=moments(m[:,192:],sd,law)[0]
    clean=abs(m[:,192:])
    scores={}
    i=np.arange(len(y))
    for typ,target in [("excess",oracle),("observed",answer),("clean",clean)]:
        vals=risk(r["pred"],target)
        scores[typ]=vals
        scores[typ+"_base"]=risk(r["base"],target)
        scores[typ+"_routed"]=vals[i,:,rr.astype(int),rr.astype(int)]
    return dict(**scores,var=var,mae=abs(var-sd*sd),terms=terms,route=rr,
                atom_error=(rr!=(law=="outer")),rounded=(y.min(axis=1)<.025),
                times=r["times"]*1000/len(y))

def summarize(arr,idx):
    def describe(d):
        estimates=d.mean(axis=(0,1))
        samples=d[np.arange(2)[:,None,None],idx].mean(axis=(0,2))
        return dict(mean=float(estimates),streams=d.mean(axis=1).tolist(),
                    ci=np.quantile(samples,[.025,.975]).tolist())
    summary={k:np.mean(v,axis=tuple(range(2 if k!="times" else 1))).tolist() for k,v in arr.items()}
    dif={}
    for key in ["mae","excess_routed","observed_routed","clean_routed"]:
        z=arr[key]
        for j in [0,1,2]:
            dif[key+"_"+EST[j]+"_minus_high"]=describe(z[:,:,j]-z[:,:,3])
    z=arr["excess"]
    dif["fold_minus_absolute_high_inner_inverse"]=describe(z[:,:,3,0,0]-z[:,:,3,0,2])
    dif["clip_minus_absolute_high_outer_inverse"]=describe(z[:,:,3,1,1]-z[:,:,3,1,2])
    dif["df_minus_high_fixed_fold_inner"]=describe(z[:,:,1,0,0]-z[:,:,3,0,0])
    dif["df_minus_high_fixed_clip_outer"]=describe(z[:,:,1,1,1]-z[:,:,3,1,1])
    for j,k in enumerate(["pc","alt","kernel"]):
        dif[k+"_minus_high"]=describe(arr["excess_base"][:,:,j]-arr["excess_routed"][:,:,3])
    for j,k in enumerate(["cross","high"]):
        a=arr["terms"][:,:,j]
        dif["centered_moment_"+k]=describe(a[:,:,0]-a[:,:,1]-a[:,:,2]-summary["truth"])
    return dict(metrics=summary,contrasts=dif)

def run():
    seal=json.loads((OUT/"sealed.json").read_bytes())
    require(seal["kernels"]==source() and seal["preflight"]==sha(OUT/"preflight.json"),"source changed")
    require(len(seal["files"])==32,"missing predictions")
    idx=np.random.default_rng(122391).integers(B,size=(2,5000,B))
    dest=OUT/"metrics"
    dest.mkdir(exist_ok=False)
    results={}
    hashes={}
    for feat in FEATS:
        bank=projected() if feat=="resnet" else None
        batches=[latent(feat,s,bank) for s in SEEDS]
        for n in (72,192):
            for sd in (.2,.5):
                for law in LAWS:
                    name=f"{feat}_{n}_{int(sd*10)}_{law}"
                    rows=[]
                    for seed,batch in zip(SEEDS,batches,strict=True):
                        t=tag(feat,seed,n,sd,law)
                        f=OUT/"predictions"/(t+".npz")
                        require(sha(f)==seal["files"][t],t)
                        with np.load(f) as raw:
                            r={key:raw[key] for key in raw.files}
                        row=measure(feat,seed,n,sd,law,*batch,r)
                        row["truth"]=np.full(B,sd**2)
                        rows.append(row)
                    arr={k:np.stack([a[k] for a in rows]) for k in rows[0]}
                    results[name]=summarize(arr,idx)
                    f=dest/(name+".npz")
                    np.savez_compressed(f,**arr)
                    hashes[name]=sha(f)
                    v=results[name]["metrics"]
                    print(name,np.round(v["mae"],5),np.round(v["excess_routed"],5),flush=True)
    write(OUT/"audit.json",dict(utc=now(),hashes=hashes,seal=sha(OUT/"sealed.json"),results=results))
if __name__=="__main__":
    run()
