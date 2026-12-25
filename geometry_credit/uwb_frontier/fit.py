from engine import *
def fit(s,n,a,d):
    m=getmodel(n,s,True).train()
    batches=np.load(OLD/'input'/f'{s}.npy')
    opt=torch.optim.Adam(m.parameters(),lr=.025)
    log=[];t0=time.perf_counter()
    for ix in batches:
        opt.zero_grad(set_to_none=True)
        p=output(m,inputs(a,ix))
        obj=(p-torch.tensor(a['label'][ix])).square().mean()
        obj.backward()
        m.ctrl.grad[:,1]=0.
        assert torch.isfinite(obj) and all(torch.isfinite(p.grad).all() for p in m.parameters())
        opt.step();log.append(obj.item())
    dt=time.perf_counter()-t0
    assert not torch.any(m.ctrl[:,1]!=0.)
    torch.save(m.state_dict(),d/f'{s}_{n}.pt')
    print(s,n,round(dt,2),np.mean(log[-20:]),flush=True)
    return dict(log=log,seconds=dt,params={k:z.tolist() for k,z in m.state_dict().items()})
if __name__=='__main__':
    guard()
    a=original();d=R/'train';d.mkdir()
    history={f'{s}_{n}':fit(s,n,a,d) for s in SEEDS for n in NEW}
    write(d/'fit.json',dict(history=history,pre=verify(R/'pre'),utc=now()))
    seal(d)
