from model import *
def fit(arm):
    assert arm in TRAIN
    par=verify_code()
    assert get(OUT/'freeze'/'plan.json')['data']==verify(PRE/'data')
    d=OUT/arm;d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(parent=par,utc=now(),pre=verify(OUT/'preflight')))
    for seed,init,key in names(arm):
        x=loadset(PRE/'data'/f'{seed}.npz')
        model=Mix(init)
        opt=torch.optim.Adam(model.parameters(),lr=.025)
        for j in range(96):
            sl=slice(32*j,32*j+32)
            digest=hashlib.sha256(b''.join(x[k][sl].tobytes() for k in sorted(x))).hexdigest()
            sp,y=fullsample(x,sl,True)
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss=bitloss(model(sp,arm),y)
            loss.backward()
            g=[float(a.grad.norm()) for a in model.parameters() if a.grad is not None]
            norm=math.hypot(*g)
            assert torch.isfinite(loss) and math.isfinite(norm),(key,j)
            opt.step()
            elapsed=time.perf_counter()-start
            row=dict(seed=seed,init=init,j=j+1,bits=loss.item(),hash=digest,norm=norm,g=g,time=elapsed)
            with (d/'steps.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
        torch.save(model.state_dict(),d/f'{seed}_{init}_096.pt')
        print(key,flush=True)
    seal(d)
if __name__=='__main__':fit(sys.argv[1])
