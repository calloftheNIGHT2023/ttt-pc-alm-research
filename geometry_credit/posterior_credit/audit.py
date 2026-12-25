"""Independent direct solves, exact scoring and paired task-level checks."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.special import erf,softmax,expit
P=Path(__file__).resolve().parent
E=P/"evidence"
arms=("Reset","Fixed","Adaptive","Dynamic","Kernel")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads((E/p).read_bytes())
def require(ok):
    if not ok:raise ValueError("integrity check failed")
def check(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=False)
    return float(np.max(abs(a-b)))
def generate(seed,n,off,N):
    rng=np.random.default_rng(100000*seed+1000*n+off)
    X,T,W,U,A,B=[rng.standard_normal((N,)+s) for s in [(n,4),(32,4),(4,8),(4,1),(n,),(32,)]]
    return (X,abs((X@(U/2))[:,:,0]+.3*A),T,W/2),abs((T@(U/2))[:,:,0]+.3*B)
def F(x,s):
    return x*erf(x/s/np.sqrt(2))+np.sqrt(2/np.pi)*s*np.exp(-.5*(x/s)**2)
def solve(name,p,X,Y,T,W):
    Xt=X.transpose(0,2,1)
    if name=="Kernel":
        beta=np.linalg.solve(1+(X@Xt)**2/16+np.eye(X.shape[1])*np.exp(p[0].clip(-6,6)),
                            (Y**2-.09)[:,:,None])
        meansq=((1+(T@Xt)**2/16)@beta)[:,:,0]
        return np.exp(p[1].clip(-4,4))*F(np.maximum(meansq,1e-14)**.5,.3)+p[2],None
    G=Xt@X
    H=G+.36*np.eye(4)
    R=np.linalg.solve(H,Xt)
    scale=.3*np.sqrt(1+(T*(T@np.linalg.inv(H))).sum(2,keepdims=True))
    pow0=1e-8+np.mean(Y**2,1,keepdims=True)
    last=pow0
    hist=0
    for i in range(12):
        Z=X@W
        a=Z-hist
        signed=Y[:,:,None]*np.tanh(Y[:,:,None]*a*np.exp(-p[0].clip(-4,4))/.09)
        if name in ("Dynamic","Adaptive"):
            r=1e-8+np.mean((Y[:,:,None]-np.abs(Z))**2,1)
            k,l,m=p[2:].reshape(12,3)[i]
            g=np.clip(k+l*np.log(r/pow0)+m*np.log(r/last),-6,6)
            last=r
        if name=="Dynamic":
            reg=.36*np.exp(g)
            Ht=G[:,None]+reg[:,:,None,None]*np.eye(4)
            rhs=(Xt@signed).transpose(0,2,1)[:,:,:,None]
            W=np.linalg.solve(Ht,rhs)[:,:,:,0].transpose(0,2,1)
        else:
            if name=="Adaptive":hist=.5*expit(g)[:,None,:]*(signed-a)
            if name=="Fixed":hist=.5*expit(p[2].clip(-6,6))*(signed-a)
            W=R@signed
    proj=X@W
    wt=softmax(-np.sum((abs(proj)-Y[:,:,None])**2,axis=1)*np.exp(p[1].clip(-4,4))/.18,axis=1)
    return np.sum(wt[:,None,:]*F(T@W,scale),axis=2),proj
def exact(X,y,T):
    n=len(y)
    bits=np.arange(2**(n-1))[:,None]>>np.arange(n-1)&1
    S=np.column_stack([np.ones(len(bits)),1-2*bits])
    t=y*S
    C=np.linalg.inv(X.T@X+.36*np.eye(4))
    W=t@X@C
    mass=softmax(np.sum(W*(t@X),1)/.18)
    mean=F(W@T.T,.3*np.sqrt(1+np.sum((T@C)*T,1)))
    return mass,mean,mass@mean
def metric(data,answer,proj,output):
    X,y,T,_=data
    stats={}
    def append(key,x):stats.setdefault(key,[]).append(x)
    for i in range(len(y)):
        pr,m,oracle=exact(X[i],y[i],T[i])
        def score(k,a):
            append(k,np.mean((a-oracle)**2))
            append(k+"_mse",np.mean((a-answer[i])**2))
        score("ref",oracle)
        for a in arms:
            score(a,output[a][i])
            if a=="Kernel":continue
            v=proj[a][i]
            ids=((v[1:]<0)!=(v[0]<0)).T@(1<<np.arange(len(v)-1))
            u,counts=np.unique(ids,return_counts=True)
            mass=pr[u].sum()
            append(a+"_mass",mass)
            append(a+"_count",len(u))
            require(mass>0)
            cond=pr[u]/mass
            sub=cond@m[u]
            rem=pr.copy()
            rem[u]=0
            check(sub-oracle,rem.sum()*sub-rem@m,1e-11)
            # Direct energy from the original signed ridge objective on the pool.
            signs=np.where((v<0)!=(v[0]<0),-1.,1.).T
            t=signs*y[i]
            w=np.linalg.solve(X[i].T@X[i]+.36*np.eye(4),X[i].T@t.T)
            energy=((X[i]@w-t.T)**2).sum(0)+.36*(w*w).sum(0)
            unique=np.unique(ids,return_index=True)[1]
            check(softmax(-energy[unique]/.18),cond,1e-10)
            dup=softmax(-energy/.18)@m[ids]
            check(dup,(counts*cond)@m[u]/(counts@cond),1e-10)
            for label,pred in [("first",m[ids[0]]),("best",m[u[pr[u].argmax()]]),
                               ("equal",m[u].mean(0)),("duplicate",dup),("restricted",sub)]:
                score(a+"_"+label,pred)
    return {k:np.asarray(v,dtype=float) for k,v in stats.items()}
def paired(z):
    idx=np.random.default_rng(122491).integers(128,size=(2,5000,128))
    boots=z[np.arange(2)[:,None,None],idx].mean((0,2))
    lo,hi=np.quantile(boots,[.025,.975])
    return dict(mean=float(z.mean()),ci=[float(lo),float(hi)],streams=z.mean(1).tolist(),
                passes=bool(lo>0 and min(z.mean(1))>0))
def main():
    pre,lock,sealed=map(read,["preflight.json","locked.json","sealed.json"])
    require(sha(E/"locked.json")==sealed["lock"] and sha(E/"preflight.json")==lock["preflight"])
    require(pre["sources"]==lock["sources"])
    for k,h in lock["sources"].items():require(sha(P/k)==h)
    result=dict(sealed=sha(E/"sealed.json"))
    for n in [8,12]:
        records=[]
        selection={}
        errors=[]
        times={a:[] for a in arms}
        for seed in [122411,122412]:
            selection[str(seed)]={}
            key=f"{n}_{seed}.npz"
            chk,out=E/"fit"/key,E/"predictions"/key
            require(sha(chk)==lock["sha"][key] and sha(out)==sealed["sha"][key])
            data,answer=generate(seed,n,300,128)
            val,target=generate(seed,n,200,64)
            pred,proj={},{}
            with np.load(chk) as states,np.load(out) as chosen:
                for a in arms:
                    losses=[]
                    for step in (24,48,72,96):
                        yy,_=solve(a,states[f"{a}_{step}"],*val)
                        losses.append(np.mean((yy-target)**2))
                    errors.append(check(np.array(losses),states[a+"_select"]))
                    step=24*(np.argmin(losses)+1)
                    require(step==24*(1+np.argmin(states[a+"_select"])))
                    selection[str(seed)][a]=int(step)
                    v,z=solve(a,states[f"{a}_{step}"],*data)
                    pred[a]=chosen[a]
                    errors.append(check(v,pred[a]))
                    times[a].extend(chosen[a+"_ms"].tolist())
                    if z is not None:
                        proj[a]=chosen[a+"_support"]
                        errors.append(check(z,proj[a]))
                    if a=="Adaptive":
                        errors.extend([check(chosen["activity"],pred[a]),check(chosen["activity_support"],proj[a])])
            records.append(metric(data,answer,proj,pred))
        combined={k:np.stack([r[k] for r in records]) for k in records[0]}
        pairs=[(a,"Adaptive") for a in ("Fixed","Reset","Dynamic","Kernel","Adaptive_restricted")]
        pairs.extend([("Adaptive_"+k,"Adaptive_restricted") for k in ["first","best","equal","duplicate"]])
        contrasts={a+"_minus_"+b+s:paired(combined[a+s]-combined[b+s]) for a,b in pairs for s in ("","_mse")}
        raw=E/f"tasks_{n}.npz"
        if not raw.exists():
            require(not (E/"audit.json").exists())
            with raw.open("xb") as out:np.savez_compressed(out,**combined)
        with np.load(raw) as stored:
            require(set(stored.files)==set(combined))
            for k,x in combined.items():check(x,stored[k],1e-10)
        result[str(n)]=dict(sha=sha(raw),selection=selection,replay_max=max(errors),contrasts=contrasts,
            means={k:float(x.mean()) for k,x in combined.items()},ms={k:float(np.median(x)) for k,x in times.items()})
        print(n,"max replay deviation",max(errors),"Adaptive",result[str(n)]["means"]["Adaptive"])
    if (E/"audit.json").exists():
        def compare(a,b):
            if isinstance(a,dict):
                require(a.keys()==b.keys())
                for k,x in a.items():compare(x,b[k])
            elif isinstance(a,str):require(a==b)
            elif isinstance(a,bool):require(a is b)
            else:check(np.asarray(a),np.asarray(b),1e-8)
        compare(result,read("audit.json"))
    else:
        with (E/"audit.json").open("x") as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
if __name__=="__main__":main()
