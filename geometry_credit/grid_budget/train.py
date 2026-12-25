from solver import *
def train(a):
    assert a in ARMS and get(R/'data'/'freeze.json')['pre']==setup()
    d=R/a;d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),data=verify(R/'data'),pre=setup()))
    for task,s,key in jobs(a):
        with np.load(R/'data'/f'{s}.npz') as v:x=dict(v)
        model=Solver().float()
        opt=torch.optim.Adam(model.parameters(),lr=.025)
        for i in range(64):
            sl=slice(i*16,i*16+16)
            y,w,z=[torch.tensor(x[k][sl],dtype=torch.float32) for k in ['y','w',task]]
            t=time.perf_counter();opt.zero_grad(set_to_none=True)
            p=model(y,w,a);obj=loss(p,z);obj.backward()
            gs=[float(v.grad.norm()) for v in model.parameters() if v.grad is not None]
            norm=math.hypot(*gs)
            assert math.isfinite(norm) and torch.isfinite(obj),(key,i,norm)
            opt.step()
            tm=time.perf_counter()-t
            rec=dict(key=key,j=i+1,loss=obj.item(),norm=norm,gs=gs,batch=digest(x,sl),sec=tm)
            with (d/'train.jsonl').open('a') as f:print(json.dumps(rec,allow_nan=False),file=f)
        torch.save(model.state_dict(),d/(key+'.pt'))
        print(key,flush=True)
    seal(d)
if __name__=='__main__':train(sys.argv[1])
