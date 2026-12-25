from net import *
def run(arm):
    assert arm in ALL
    parent=verify_plan()
    assert verify(PRE/'data')==get(OUT/'pre'/'freeze.json')['data']
    d=OUT/arm;d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),pre=parent))
    for seed,init,key in names(arm):
        model=Solver(init)
        opt=torch.optim.Adam(model.parameters(),lr=.025)
        x=loadset(PRE/'data'/f'{seed}.npz')
        for j in range(96):
            sl=slice(j*32,j*32+32)
            sp,y=fullsample(x,sl,True)
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss=bitloss(model(sp,arm),y)
            loss.backward()
            gs=[float(t.grad.norm()) for t in model.parameters() if t.grad is not None]
            norm=math.hypot(*gs)
            assert torch.isfinite(loss) and math.isfinite(norm),(key,j,loss,norm)
            opt.step()
            dt=time.perf_counter()-start
            r=dict(key=key,j=j+1,loss=float(loss.detach()),gs=gs,norm=norm,sec=dt,batch=digest(x,sl))
            with (d/'steps.jsonl').open('a') as f:print(json.dumps(r,allow_nan=False),file=f)
        torch.save(model.state_dict(),modelname(arm,key))
        print(key,flush=True)
    seal(d)
if __name__=='__main__':run(sys.argv[1])
