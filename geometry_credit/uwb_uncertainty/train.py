from unc import *
def witness():
    plus=np.eye(3)[[0,0,1,1,2]];plus[3]*=-1
    minus=plus.copy();minus[1]*=-1
    t=.2;v=t*np.array([1.,-1.,0.,0.,0.])
    def P(U):return np.eye(5)-U@np.linalg.pinv(U)
    def value(m):
        g=np.clip(1-2*v*m/(.04+v*v),0,2)
        return (np.linalg.pinv(minus)@(g*v))[0]
    def step(m,U,z):return m+P(U)@(z-m)
    # Unequal ranges in the first two collinear directions.
    anchors=-plus*np.arange(2.,7.)[:,None]
    dist=np.linalg.norm(anchors,axis=1)
    rows=[]
    for h in [.08,.04,.02,.01]:
        offset=np.array([.3*h,h,-.25*h])
        z=np.linalg.norm(offset-anchors,axis=1)-dist
        dh=np.linalg.pinv(plus)@z
        bh=np.linalg.norm(dh-anchors,axis=1)-dist-plus@dh
        a=P(plus)@z;b=P(plus)@(z-bh)
        rows.append([np.linalg.norm(a),np.linalg.norm(b),abs((np.linalg.pinv(minus)@a)[0]),abs((np.linalg.pinv(minus)@b)[0])])
    order=np.log2(np.array(rows[:-1])/np.array(rows[1:]))
    assert np.max(abs(order[-1]-[2,3,2,3]))<.08,(order,rows)
    hist=[step(step(0,u,v),minus,v) for u in (plus,minus)]
    preds=np.array(list(map(value,hist)));truth=np.array([0.,t])
    assert np.allclose(preds,truth) and abs(value(P(minus)@v)-t)<1e-12
    assert np.linalg.norm(P(plus)@(plus[:,0]*t))<1.e-12
    rng=np.random.default_rng(1222710);err=0.
    for _ in range(100):
        U=rng.normal(size=(5,3));U/=np.linalg.norm(U,axis=1)[:,None]
        eps,m=rng.normal(size=(2,5));z=U@rng.normal(size=3)+eps
        nxt=step(m,U,z);l=nxt-P(U)@z
        gain=np.sum((eps-P(U)@z)**2)-np.sum((eps-nxt)**2)
        err=max(err,abs(gain-(2*eps@l-l@l)),abs(np.sum((eps-m)**2)-np.sum((eps-nxt)**2)-np.sum((P(U)@(eps-m))**2)))
    assert err<1.e-11
    q=rng.normal(size=(2000,3));ph=rng.normal(size=q.shape);ex=rng.normal(size=q.shape)*.1
    length=lambda x:np.linalg.norm(x,axis=1)
    uq=q/length(q)[:,None];up=ph/length(ph)[:,None]
    gap=np.abs(length(ph+ex)-length(ph)-(uq*ex).sum(1))
    bound=np.minimum(2*length(ex),length(up-uq)*length(ex)+length(ex)**2/(2*length(ph)))
    assert (gap<=bound+1.e-12).all()
    noise=np.array([.01,.25]);gate=.04/(.04+noise)
    loss=lambda g:np.mean(.04*(1-g)**2+noise*g*g)
    flat=.04/(.04+noise.mean())
    assert loss(gate)<loss(flat)
    p0=.04/2.04
    g0=lambda l:1.+p0/(1-p0)-4*l/(1-p0)
    assert abs(g0(.25))+abs(g0(.25*p0)-1)<1.e-12
    return dict(bound_max_ratio=float(max(gap/bound)),adaptive=loss(gate),constant=loss(flat),orders=order.tolist(),norms=rows,carry=preds.tolist(),bayes_restricted=t*t/4,reset=t*t/2,gap=err)
def freeze():
    R.mkdir(exist_ok=False,parents=True)
    d=R/'freeze';d.mkdir()
    data=o.pathhash()
    assert len(set(data.values()))==19
    write(d/'record.json',dict(prior=prior(),source=source(),data=data,cal=CAL,train=TRAIN,dev=DEV,test=TEST,utc=now()))
    seal(d)
def pre():
    h=guard()
    if not (R/'build').exists():build()
    W=witness()
    V,b=calibrate();a=contexts(TRAIN,V,b);a['label']=labels(TRAIN,a)
    z={k:v[:64] for k,v in a.items()}
    native_check={};grad={};zero={}
    for n in ARMS:
        m=init(n)
        args=inputs(z);y=torch.from_numpy(z['label'])
        if n in NEW:
            with torch.no_grad():
                zero[n]=float((apply(m,n,args)-apply(init('SF'),'SF',args)).abs().max())
                assert zero[n]<1.e-10
                m.coeff[:]=torch.tensor([.03,-.06,.07,.02,-.08,.03,-.025,.04],dtype=torch.float64)
        native_check[n]=match(m,n,z)
        def loss():return (apply(m,n,args)-y).square().mean()
        loss().backward()
        param=m.coeff if n in NEW else (m.ctrl if hasattr(m,'ctrl') else m.lam)
        grad[n]=[]
        for col in (range(8) if n in NEW else [None]):
            if col is None:loc=tuple(np.unravel_index(param.grad.abs().argmax().item(),tuple(param.shape)))
            else:loc=(int(param.grad[:,col].abs().argmax()),col)
            g=param.grad[loc].item()
            with torch.no_grad():
                before=param[loc].item();param[loc]=before+1.e-6;u=loss().item()
                param[loc]=before-1.e-6;v=loss().item();param[loc]=before
            fd=(u-v)/2.e-6
            assert abs(fd-g)<1e-6 and abs(g)>1e-12,(n,g,fd)
            grad[n].append([g,fd])
    check=dict(freeze=h,build=verify(R/'build'),witness=W,zero=zero,native=native_check,gradient=grad,torch=str(torch.__version__),numpy=np.__version__)
    print('passed precheck',W,max(map(max,native_check.values())),len(a['Y']),flush=True)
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
    for s,n in [(s,n) for s in SEEDS for n in ARMS]:
        m=init(n).train()
        opt=torch.optim.Adam(m.parameters(),lr=.025)
        logs=[];tic=time.perf_counter()
        for ix in np.load(R/'pre'/f'{s}.npy'):
            opt.zero_grad(set_to_none=True)
            z=apply(m,n,inputs(a,ix))
            loss=(z-torch.from_numpy(a['label'][ix])).square().mean()
            loss.backward()
            if n in o.STATIC+CUSTOM+["SL"]:m.ctrl.grad[:,1]=0.
            assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
            opt.step();logs.append(loss.item())
        if n in o.STATIC+CUSTOM+["SL"]:assert not m.ctrl[:,1].any()
        sec=time.perf_counter()-tic
        torch.save(m.state_dict(),d/f'{s}_{n}.pt')
        history[f'{s}_{n}']=dict(seconds=sec,loss=logs,weights={k:v.tolist() for k,v in m.state_dict().items()})
        print(s,n,round(sec,2),round(np.mean(logs[-20:]),6),flush=True)
    write(d/'history.json',dict(pre=pre,train=history));seal(d)
if __name__=='__main__':
    freeze();pre()
    fit()
