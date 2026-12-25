from solver_dct import *
def train(arm):
    verify(ROOT/'data');verify(ROOT/'preflight')
    assert get(ROOT/'preflight'/'freeze.json')['src']==get(ROOT/'data'/'freeze.json')['src']==source()
    d=ROOT/arm
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),src=source(),data=sha(ROOT/'data'/'manifest.json'),pre=sha(ROOT/'preflight'/'manifest.json')))
    for seed in SEEDS:
        x=loadset(ROOT/'data'/f'{seed}.npz')
        for init in inits(arm):
            m=DCT(init)
            opt=torch.optim.Adam(m.parameters(),lr=.025)
            for j in range(1,97):
                ix=slice(32*(j-1),32*j)
                sp,y=fullsample(x,ix,True)
                dig=hashlib.sha256()
                for k in sorted(x):dig.update(x[k][ix].tobytes())
                start=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                p=m(sp,arm)
                obj=bitloss(p,y)
                obj.backward()
                g=[a.grad.norm().item() for a in m.parameters() if a.grad is not None]
                norm=math.hypot(*g)
                if not math.isfinite(norm) or not torch.isfinite(obj):
                    write(d/'failed.json',dict(seed=seed,init=init,j=j,norm=str(norm)))
                    raise ValueError('nonfinite')
                opt.step()
                rec=dict(seed=seed,init=init,j=j,hash=dig.hexdigest(),g=g,norm=norm,bits=obj.item(),time=time.perf_counter()-start)
                with (d/'steps.jsonl').open('a') as f:print(json.dumps(rec,allow_nan=False),file=f)
                if j%24==0:
                    torch.save(m.state_dict(),d/f'{seed}_{init}_{j:03}.pt')
                    print(seed,init,j,obj.item(),flush=True)
    seal(d)
if __name__=='__main__':train(sys.argv[1])
