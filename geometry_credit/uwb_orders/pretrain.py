from core_order import *
def witness():
    # Paired responses from the two original vector formulae, no expansion in this routine.
    U=np.array([[1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
    def pair(x,y):
        r=np.linalg.norm(x+U,axis=1);u=(x+U)/r[:,None]
        return u*(y-r)[:,None],u
    rows=[]
    for a in [0,1,2]:
        for t in [.004,.002,.001]:
            val=[]
            for d in [-t,t]:
                y=1+d*np.array([10,a,a,a,a])
                E,_=pair(np.zeros(3),y)
                step=.5*E.mean(0);h=.5*(-step+.5*E)
                G,u=pair(step,y);V=pair(step-h,y)[0].mean(0)
                C=G.mean(0)+.5*(step-(u*(u@step)[:,None]).mean(0))
                val.append([np.linalg.norm(step+.5*v+[2.,0.,0.])-2 for v in [C,V]])
            v=np.array(val);est=np.array([np.diff((v*v).mean(0))[0],np.diff(v.var(0))[0]])/t**4
            ref=np.array([1.19*a*a-1.155,4.2*(.1875*a*a-.275)])
            rows.append(dict(a=a,t=t,observed=est.tolist(),limit=ref.tolist(),error=float(abs(est-ref).max())))
        assert rows[-1]['error']<.0003 and rows[-1]['error']<rows[-2]['error']<rows[-3]['error']
    return rows
def defect(a):
    x=a['A'][:32].mean(1);z=x[:,None]-a['A'][:32];D=np.linalg.norm(z,axis=-1,keepdims=True)
    u=z/D;al=.62;be=.71;lam=.12
    errs=[]
    unit=lambda a:a/np.linalg.norm(a,axis=-1,keepdims=True)
    for t in [.04,.02,.01,.005]:
        r=t*np.array([.8,-.3,.5,.7,-.9])[None,:,None];y=D+r
        d=be*(u*r).mean(1,keepdims=True)/(1+lam);h=al*(-d+be*r*u)
        v=z+d;U=unit(v)
        dot=lambda x,y:(x*y).sum(-1,keepdims=True)
        exact=(y*unit(v-h)-(v-h)).mean(1)-(y*U-v).mean(1)-al*((1+lam)*d[:,0]-(U*dot(U,d)).mean(1))
        check=(y*(unit(v-h)-U)-al*(d-U*dot(d,U))).mean(1)
        assert np.max(abs(exact-check))<1e-13
        l=dot(u,d);w=d-u*l
        approx=((al*((1+(1+al)*be)*r-(1+al)*l)*w-al**2/2*dot(w,w)*u)/D).mean(1)
        errs.append([float(np.linalg.norm(exact)),float(np.linalg.norm(exact-approx))])
    order=np.log2(np.array(errs[:-1])/np.array(errs[1:]))
    assert np.max(abs(order[-1]-[2,3]))<.06
    return dict(norms=errs,orders=order.tolist())
def prep():
    R.mkdir(parents=True,exist_ok=True)
    p=R/'freeze';p.mkdir()
    ids=pathhash()
    assert len(set(ids.values()))==len(ids)
    write(p/'plan.json',dict(source=source(),data=ids,train=TRAIN,dev=DEV,test=TEST,cal=CAL,utc=now()))
    seal(p)
    return validate()
def validate():
    h=guard()
    V,b=calibrate();a=contexts(TRAIN,V,b);a['label']=labels(TRAIN,a)
    z={k:v[:96] for k,v in a.items()}
    native_check={};grad={}
    for n in ARMS:
        m=init(n)
        native_check[n]=e.match(m,base(n),z)
        if n not in FROM and n!='LM':
            args=inputs(z,slice(0,16));y=torch.from_numpy(z['label'][:16])
            def loss():return (output(m,args)-y).square().mean()
            loss().backward()
            param=m.ctrl if hasattr(m,'ctrl') else m.lam
            loc=tuple(np.unravel_index(param.grad.abs().argmax().item(),tuple(param.shape)))
            g=param.grad[loc].item()
            with torch.no_grad():
                old=param[loc].item();param[loc]=old+1.e-5;u=loss().item()
                param[loc]=old-1.e-5;v=loss().item();param[loc]=old
            fd=(u-v)/2.e-5
            assert abs(fd-g)<1e-6 and abs(g)>1e-12,(n,g,fd)
            grad[n]=[g,fd]
    check=dict(freeze=h,witness=witness(),defect=defect(a),native=native_check,gradient=grad,torch=str(torch.__version__),numpy=np.__version__)
    print('passed precheck',check['defect'],max(map(max,native_check.values())),flush=True)
    d=R/'pre';d.mkdir()
    np.savez(d/'train.npz',**a)
    np.savez(d/'anchors.npz',V=V,b=b)
    for s in SEEDS:
        rng=np.random.default_rng(s)
        np.save(d/f'{s}.npy',np.array([rng.choice(len(a['Y']),32,replace=False) for _ in range(160)]))
    write(d/'checks.json',check);seal(d)
def fit():
    guard();pre=verify(R/'pre')
    d=R/'train';d.mkdir()
    a=dict(np.load(R/'pre/train.npz'))
    history={}
    for s,n in models():
        if n=='LM' or n in FROM:continue
        m=init(n).train()
        opt=torch.optim.Adam(m.parameters(),lr=.025)
        logs=[];tic=time.perf_counter()
        for ix in np.load(R/'pre'/f'{s}.npy'):
            opt.zero_grad(set_to_none=True)
            z=output(m,inputs(a,ix))
            loss=(z-torch.from_numpy(a['label'][ix])).square().mean()
            loss.backward()
            if n in STATIC:m.ctrl.grad[:,1]=0.
            assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            opt.step();logs.append(loss.item())
        if n in STATIC:assert not m.ctrl[:,1].any()
        sec=time.perf_counter()-tic
        torch.save(m.state_dict(),d/f'{s}_{n}.pt')
        history[f'{s}_{n}']=dict(seconds=sec,loss=logs,weights={k:v.tolist() for k,v in m.state_dict().items()})
        print(s,n,round(sec,2),round(np.mean(logs[-20:]),6),flush=True)
    write(d/'history.json',dict(pre=pre,train=history));seal(d)
if __name__=='__main__':
    prep()
    fit()
