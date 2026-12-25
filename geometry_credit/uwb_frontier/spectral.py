from engine import *
import solver
MODES=['Compact','SC','C0','PC','Vector','Free','SF','GN','SG','LM','Robust','NoProj','SN','Flex']
def curve(n,m,sv,h):
    pars=par(m,n)[:64].reshape(8,8)
    p=np.ones_like(sv);d=np.zeros_like(sv);f=d.copy()
    D=[];N=[];c=[]
    for k,(b,v,t,a,a2,mu,r,pre) in enumerate(pars):
        l=pre if k==0 else np.exp(np.clip(b+v*np.log(.01),-9,3))
        if n in ['GN','SG','Robust','LM']:
            new=p*(1-(1 if n=='LM' else 1.3*t)*sv/(sv+l/5))
        else:
            if n in ['Free','SF','Vector','PC']:
                A=-sv*(p+(mu if n in ('Free','SF') else 0.)*d)+f
                new=(p+t*A+l)/(1+l)
                f=-a*sv*(new-p)+(a2 if n in ('Free','SF') else a)*t*A
            else:
                A=-sv*p
                if k:
                    A+=al*d+an*prev*(p-1)
                    if n not in ['NoProj','SN']:A-=ap*sv*d
                new=(p+t*A+l)/(1+l)
                al=a;an=mu if n=='Flex' else a;ap=a2 if n=='Flex' else a
            prev=l
        d=new-p;p=new
        c.append(p)
        D.append((h*p**2).sum(1))
        N.append((h*(1-p)**2/(5*sv)).sum(1))
    return np.stack(D),np.stack(N),np.stack(c)
@torch.no_grad()
def derivatives(n,m):
    ids,X,s,h,L=layouts()
    A=X[:,:5];Q=X[:,5:];x=A.mean(1)
    y=np.linalg.norm(A-x[:,None],axis=-1)
    U=(x[:,None]-A)/y[:,:,None]
    J=(x[:,None]-Q);J/=np.linalg.norm(J,axis=2,keepdims=True)
    V=np.linalg.eigh(U.transpose(0,2,1)@U/5)[1]
    ds=np.eye(8)*1.e-5
    pairs=np.concatenate([ds,-ds])
    shift=pairs[None,:,:3]+x[:,None]
    init=torch.from_numpy(shift.reshape(-1,1,3)).expand(-1,8,-1)
    args=[torch.from_numpy(a) for a in (np.repeat(A,16,axis=0),(y[:,None]+pairs[None,:,3:]).reshape(-1,5),np.repeat(Q,16,axis=0))]
    old=solver.start;our=globals()['start']
    import front,common
    tmp=lambda *_:(init,None,None)
    try:
        solver.start=front.start=common.start=tmp
        val=forward(m,args).numpy().reshape(8,8,16,3)
    finally:solver.start=old;front.start=common.start=our
    slopes=(val[:,:,:8]-val[:,:,8:])/2.e-5
    D,N,c=curve(n,m,s,h)
    dl=np.square(slopes[:,:,:3]).sum(2).mean(-1)
    nl=np.square(slopes[:,:,3:]).sum(2).mean(-1)
    # verify the whole operator as well as its trace
    C=(V[None]*c[:,:,None,:])@V.transpose(0,2,1)
    dl0=C@J.transpose(0,2,1)
    nl0=(np.linalg.pinv(U).transpose(0,2,1)@(np.eye(3)-C))@J.transpose(0,2,1)
    err=max(float(abs(D-dl).max()),float(abs(N-nl).max()),float(abs(slopes-np.concatenate([dl0,nl0],axis=2)).max()))
    assert err<1.e-6,(n,err)
    return err
def intervals(line,others):
    D,N=line
    lo=0.;hi=1.e100
    for d,n in others:
        if abs(D-d)<1.e-13:
            if N>=n-1.e-13:return None
        elif D>d:hi=min(hi,(n-N)/(D-d))
        else:lo=max(lo,(n-N)/(D-d))
    return [lo,hi if hi<1e99 else None] if lo+1e-10<hi else None
def theory(tm):
    ids,X,s,h,L=layouts()
    res={};checks={}
    for seed in SEEDS:
        lines={}
        for n in MODES:
            m=getmodel(n,seed)
            if n in NEW:checks[f'{seed}_{n}']=derivatives(n,m)
            D,N,_=curve(n,m,s,h)
            for j in range(8):lines[key(seed,n,j+1)]=np.array([D[j],N[j]]).T
        def med(z):return np.median(tm[z])
        for group,mask in [('all',L>0),('high',L>np.median(L)),('low',L<=np.median(L))]:
            coeff={z:t[mask].mean(0).tolist() for z,t in lines.items()}
            tables=[]
            for budget in BUDGET:
                cand={f:[key(seed,n,k) for n in FAMS[f] for k in steps(n) if med(key(seed,n,k))<=budget] for f in PRIMARY}
                if not all(cand.values()):continue
                rivals=sum([cand[f] for f in PRIMARY[1:]],[])
                win={z:intervals(coeff[z],[coeff[q] for q in rivals]) for z in cand['Compact']}
                grid={str(xi):{f:min((coeff[q][0]*xi+coeff[q][1],q) for q in cand[f]) for f in PRIMARY} for xi in [.1,1.,10.,100.]}
                tables.append(dict(budget=budget,win={k:w for k,w in win.items() if w},grid=grid))
            res[f'{seed}_{group}']=dict(coeff=coeff,tables=tables)
    return dict(ids=ids.tolist(),eigen=s.tolist(),query=h.tolist(),leverage=L.tolist(),checks=checks,results=res)
