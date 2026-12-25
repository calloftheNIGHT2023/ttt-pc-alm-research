from nets import *
def fit(d,seed,a,data,cache):
    m=model(a)
    optim=torch.optim.Adam(m.parameters(),lr=.018)
    start=time.perf_counter()
    losses=[]
    for i,A in enumerate(cache):
        optim.zero_grad(set_to_none=True)
        out=apply(m(A,data['w'][i]),data['z'][i],data['base'][i])
        loss=(out-data['label'][i]).square().mean()
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
        optim.step()
        losses.append(loss.item())
    dt=time.perf_counter()-start
    torch.save(m.state_dict(),d/f'{a}_{seed}.pt')
    print(seed,a,round(dt,3),round(np.mean(losses[-20:]),6),flush=True)
    return dict(sec=dt,params=sum(p.numel() for p in m.parameters()),loss=losses,read=m.read.detach().tolist(),
                table=m.tab.detach().tolist() if hasattr(m,'tab') else None)
if __name__=='__main__':
    frozen()
    d=R/'train';d.mkdir()
    rec={}
    for seed in S:
        with np.load(R/'input'/f'{seed}.npz') as fin:data={k:ten(fin[k]) for k in ['x','y','w','z','label','base']}
        tic=time.perf_counter()
        cache=[geom(x,y) for x,y in zip(data['x'],data['y'])]
        rec[f'shared_geom_{seed}']=time.perf_counter()-tic
        for a in LEARN:rec[f'{a}_{seed}']=fit(d,seed,a,data,cache)
    write(d/'training.json',rec)
    write(d/'status.json',dict(utc=now(),torch=str(torch.__version__),pre=verify(R/'pre'),input=verify(R/'input')))
    seal(d)
