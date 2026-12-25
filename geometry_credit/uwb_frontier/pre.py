from spectral import *
def limit():
    # Generic small perturbations. Dynamic and zero-residual scheduling should differ by third order.
    ids,X,s,h,L=layouts()
    A=X[:,:5];x=A.mean(1);Q=X[:,5:];Y=np.linalg.norm(A-x[:,None],axis=2)
    a=getmodel('Compact',SEEDS[0]);b=getmodel('C0',SEEDS[0]);val=[]
    with torch.no_grad():
        for t in [.01,.005,.0025]:
            args=map(torch.from_numpy,[A,Y+t*np.array([.3,-.4,.8,-.5,.1]),Q])
            args=tuple(args);w=torch.from_numpy(x+t*np.array([.3,.5,-.7]))[:,None].expand(-1,8,-1)
            va=a(*args,init=w,trace=True);vb=b(*args,init=w,trace=True)
            val.append(float(torch.linalg.norm(va[3]-vb[3])))
    return dict(errors=val,exponent=np.log2(np.array(val[:-1])/val[1:]).tolist())
def preflight():
    if not (R/'build'/'simd.dll').exists():build()
    verify(R/'build')
    parent=prior()
    a={k:v[:128] for k,v in original().items()};test={};theory_err={};grads={}
    for seed in SEEDS:
        for n in TYPES:
            m=getmodel(n,seed,True)
            test[f'{n}_{seed}']=match(m,n,a)
            if n in MODES:theory_err[f'{n}_{seed}']=derivatives(n,m)
    for n in NEW:
        m=getmodel(n,SEEDS[0],True)
        def loss():return (output(m,inputs(a))-torch.as_tensor(a['label'])).square().mean()
        loss().backward()
        sel=m.ctrl.grad[:,2].abs().argmax().item()
        der=float(m.ctrl.grad[sel,2])
        with torch.no_grad():
            orig=float(m.ctrl[sel,2]);m.ctrl[sel,2]=orig+1e-5
            pos=float(loss());m.ctrl[sel,2]=orig-1e-5
            fd=(pos-float(loss()))/2.e-5
        assert abs(fd-der)<1e-7 and abs(der)>1e-12
        grads[n]=[der,fd]
    c=limit()
    print('max native',np.max(list(test.values())),'linear',max(theory_err.values()),'third order',c,flush=True)
    d=R/'pre';d.mkdir()
    write(d/'checks.json',dict(native=test,geometry=theory_err,grad=grads,freeze=c))
    write(d/'freeze.json',dict(source=code(),prior=parent,lib=sha(R/'build'/'simd.dll'),utc=now()))
    seal(d)
if __name__=='__main__':preflight()
