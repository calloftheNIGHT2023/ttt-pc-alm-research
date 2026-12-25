from native import *
import solver
@torch.no_grad()
def probe(a,seed):
    A,y,Q=inputs(a,np.unique(a['ids'][:,:5],axis=0,return_index=True)[1])
    x=A.mean(1)
    y=norm(x[:,None]-A).squeeze(-1)
    u=torch.tensor([1.,2.,3.],dtype=x.dtype)/math.sqrt(14)
    arms=['PC','Transfer','Drop'];ms=[model(j,seed) for j in arms]
    old=solver.start
    errors=[]
    try:
        for eps in [.01,.005,.0025]:
            w=(x+eps*u)[:,None].expand(-1,8,-1)
            solver.start=lambda *_:(w,None,None)
            v=ms[0](A,y,Q,Kmax=2,trace=True)[2][1,:,0]
            errors.append([torch.linalg.vector_norm(v-m(A,y,Q,Kmax=2,trace=True,init=w)[1,:,0],dim=-1).numpy() for m in ms[1:]])
    finally:solver.start=old
    E=np.array(errors)
    exps=np.log2(E[:-1]/E[1:])
    print('exponents',exps.min((0,2)),exps.max((0,2)),flush=True)
    assert np.max(abs(exps-np.array([2.,1.])[None,:,None]))<=.15
    return dict(errors=E.tolist(),orders=exps.tolist())
def precheck():
    ref=oldcheck()
    a=original();ar={k:z[:256] for k,z in a.items()}
    args=inputs(ar);z=packed(ar);gaps={};probe_data={};grads={}
    for seed in SEEDS:
        probe_data[str(seed)]=probe(a,seed)
        for method in METHODS:
            m=Compact(method) if method in EXTRA else model(method,seed)
            with torch.no_grad():
                torchpred=output(m,args).numpy()
                pred=predict_native(method,z,params(m,method))
                gap=float(abs(torchpred-pred).max())
                gaps[f'{method}_{seed}']=gap
                assert gap<1e-8,(method,gap)
                if method=='PC':pc=pred
                if method=='Vector':assert abs(pc-pred).max()<1e-8
    for method in EXTRA:
        m=Compact(method)
        def loss():return (m(*inputs(a,slice(32)))-torch.tensor(a['label'][:32])).square().mean()
        loss().backward()
        checks=[]
        for col in ([2,3,4,5] if method=='Flex' else [2,3]):
            j=m.ctrl.grad[:,col].abs().argmax().item()
            val=m.ctrl.grad[j,col].item()
            with torch.no_grad():
                b=m.ctrl[j,col].item()
                m.ctrl[j,col]=b+1e-5;pos=loss().item()
                m.ctrl[j,col]=b-1e-5;neg=loss().item();m.ctrl[j,col]=b
                fd=(pos-neg)/2e-5
                assert abs(fd-val)<1e-7 and abs(val)>1e-12,(method,val,fd)
                checks.append([j,col,val,fd])
        grads[method]=checks
    print('max native discrepancy',max(gaps.values()),flush=True)
    d=R/'pre';d.mkdir()
    write(d/'checks.json',dict(numeric=gaps,orders=probe_data,gradients=grads))
    write(d/'freeze.json',dict(utc=now(),old=ref,source=code(),dll=sha(R/'build'/'native.dll'),data={n:sha(csvpath(n)) for n in list(CA.values())+ROUTES}))
    seal(d)
if __name__=='__main__':
    if not (R/'build'/'native.dll').exists():print(build())
    precheck()
