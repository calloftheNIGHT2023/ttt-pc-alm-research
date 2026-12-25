from common import *
def fit(a,seed,name,d):
    seq=np.load(OLD/'input'/f'{seed}.npy')
    m=Compact(name);opt=torch.optim.Adam(m.parameters(),lr=.025)
    losses=[];start_t=time.perf_counter()
    for ix in seq:
        opt.zero_grad(set_to_none=True)
        out=m(*inputs(a,ix))
        obj=(out-torch.tensor(a['label'][ix])).square().mean()
        obj.backward()
        assert torch.isfinite(obj) and all(p.grad.isfinite().all() for p in m.parameters())
        opt.step()
        losses.append(obj.item())
    dt=time.perf_counter()-start_t
    torch.save(m.state_dict(),d/f'{name}_{seed}.pt')
    print(name,seed,round(dt,2),np.mean(losses[-20:]),flush=True)
    return dict(sec=dt,loss=losses,params={k:t.tolist() for k,t in m.state_dict().items()})
if __name__=='__main__':
    freeze()
    a=original();d=R/'train';d.mkdir()
    rec={f'{m}_{s}':fit(a,s,m,d) for s in SEEDS for m in EXTRA}
    write(d/'training.json',dict(utc=now(),pre=verify(R/'pre'),fits=rec))
    seal(d)
