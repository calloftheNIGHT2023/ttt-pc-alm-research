from solver import *
def train(d,seed,a,j,batches):
    m=Solver(j)
    opt=torch.optim.Adam(m.parameters(),lr=.025)
    hist=[];t0=time.perf_counter()
    for ix in batches:
        opt.zero_grad(set_to_none=True)
        z,_=m(*inputs(a,ix))
        loss=(z-torch.as_tensor(a['label'][ix])).square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        opt.step()
        hist.append(loss.item())
    dt=time.perf_counter()-t0
    torch.save(m.state_dict(),d/f'{j}_{seed}.pt')
    print(j,seed,round(dt,3),np.mean(hist[-10:]).round(6),flush=True)
    return dict(loss=hist,sec=dt,pars=sum(v.numel() for v in m.parameters()),params={k:x.tolist() for k,x in m.state_dict().items()})
if __name__=='__main__':
    lock()
    d=R/'train';d.mkdir()
    a=dict(np.load(R/'input'/'train.npz'))
    hist={}
    for seed in SEEDS:
        batches=np.load(R/'input'/f'{seed}.npy')
        for j in LEARN:hist[f'{j}_{seed}']=train(d,seed,a,j,batches)
    write(d/'hist.json',hist)
    write(d/'status.json',dict(utc=now(),pre=verify(R/'pre'),torch=str(torch.__version__)))
    seal(d)
