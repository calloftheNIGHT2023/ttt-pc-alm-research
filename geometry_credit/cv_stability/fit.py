from gate import unroll,cap
from common import *
CONDITIONS=('clip1','free')
METHODS=('Full','Reset')
def freeze(tr,d):
    for sub,fn in [('diagnostic','freeze.json'),('screen','freeze.json')]:
        p=d.parent/sub
        verify(p)
        for key,v in get(p/fn)['sha'].items():assert sha(HERE/key)==v
    assert get(d.parent/'screen'/'lock.json')['winner']=='r2'
    return dict(sha={k:sha(HERE/k) for k in ['PROTOCOL.md','common.py','fit.py','gate.py']},
        prior=sha(tr/'manifest.json'),screen=sha(d.parent/'screen'/'manifest.json'),
        diagnostic=sha(d.parent/'diagnostic'/'manifest.json'),torch=str(torch.__version__))
def preflight(C,B,X,tr):
    results={}
    logs=[json.loads(line) for line in (tr/'steps.jsonl').read_text().splitlines()]
    for seed in S:
        sp,y,Y=unpack(X,B,128,old.gen(seed,128),True)
        for init in ('flat','pulse'):
            for keep in [0,1]:
                m=Solver(init)
                z=loss(unroll(m,sp,y,keep,'native'),Y).mean()
                z.backward()
                g=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.))
                a=next(u for u in logs if u['seed']==seed and u['mode']==METHODS[1-keep] and u['init']==init and u['step']==1)
                assert (z.item(),g)==(a['nmse'],a['grad']),(seed,init,keep,z.item(),g,a)
                results[f'{seed}_{init}_{keep}']=[z.item(),g]
    sp,y,Y=unpack(X,B,128,old.gen(1218201,128))
    for keep in [0,1]:
        m=Solver(steps=12).double()
        with torch.no_grad():
            m.table[:,0]=-4
            m.table[:,1:]=.06
        def func():return loss(unroll(m,sp,y,keep,'r2'),Y).mean()
        func().backward()
        for name,v,i in [('c',m.phi,1),('g',m.phi,2),('p',m.phi,3),('feedback',m.table,(2,1)),('logit',m.table,(2,0)),('mix',m.phi,7)]:
            with torch.no_grad():
                ad=v.grad[i].item()
                x=v[i].item()
                v[i]=x+1e-7
                hi=func().item()
                v[i]=x-1e-7
                lo=func().item()
                v[i]=x
                fd=(hi-lo)/2e-7
                assert abs(ad-fd)<1e-5 and abs(ad)>1e-12,(name,ad,fd)
                results[name+str(keep)]=[ad,fd]
    a=torch.tensor([-.001,.02,.05,.5],dtype=torch.double,requires_grad=True)
    r=torch.tensor([.4,.1,.5,.1],dtype=torch.double,requires_grad=True)
    act=cap(torch.tensor([-.5,.3,.9,.6]),a,r,torch.ones_like(r),'r2')
    act.sum().backward()
    assert torch.allclose(a.grad,torch.tensor([3.2,2.,4.,0.],dtype=torch.double))
    assert torch.allclose(r.grad,torch.tensor([-.008,0.,.4,0.],dtype=torch.double))
    results['active_limit_dr']=r.grad.tolist()
    return results
def fit(C,d):
    d.mkdir(exist_ok=False)
    tr=prior(C)
    cfg=freeze(tr,d)
    write(d/'freeze.json',dict(utc=now(),config=cfg))
    B,X=training(C)
    write(d/'preflight.json',preflight(C,B,X,tr))
    print('preflight passed',flush=True)
    log=d/'train.jsonl'
    fail=[]
    for seed in S:
        for init in ('flat','pulse'):
            streams=old.gen(seed,128)
            all_arms=[(c,m) for c in CONDITIONS for m in METHODS]
            models={arm:Solver(init) for arm in all_arms}
            opts={arm:torch.optim.Adam(m.parameters(),lr=.02) for arm,m in models.items()}
            active=set(all_arms)
            start=time.perf_counter()
            for j in range(1,193):
                sp,y,Y=unpack(X,B,128,streams,True)
                for arm in all_arms[j%4:]+all_arms[:j%4]:
                    if arm not in active:continue
                    condition,name=arm
                    m,opt=models[arm],opts[arm]
                    t0=time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    result=unroll(m,sp,y,int(name=='Full'),'r2')
                    obj=loss(result,Y).mean()
                    obj.backward()
                    grad=vec(m)
                    norm=torch.nn.utils.get_total_norm([p.grad for p in m.parameters()])
                    key=f'{seed}_{condition}_{name}_{init}'
                    if not torch.isfinite(norm) or not torch.isfinite(obj):
                        fail.append(dict(key=key,step=j,value=str(float(norm)),nmse=str(obj.item())))
                        active.remove(arm)
                        write(d/(key+'_failure.json'),fail[-1])
                        print('nonfinite',fail[-1],flush=True)
                        continue
                    if condition=='clip1':torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    row=dict(seed=seed,init=init,arm=condition,method=name,step=j,nmse=obj.item(),grad=float(norm),
                        phi=grad[-8:].tolist(),schedule=grad[:-8].norm().item(),wall=time.perf_counter()-t0)
                    with log.open('a',encoding='utf8') as f: print(json.dumps(row,allow_nan=False),file=f)
                    if j%48==0:torch.save(m.state_dict(),d/f'{key}_{j:03}.pt')
                if j%24==0:print(seed,init,j,round(time.perf_counter()-start,1),flush=True)
    assert cfg==freeze(tr,d)
    write(d/'failures.json',fail)
    seal(d)
if __name__=='__main__':
    C,d=map(Path,sys.argv[1:])
    try:fit(C,d)
    except Exception:
        if d.exists() and not (d/'manifest.json').exists() and not (d/'exception.txt').exists():
            (d/'exception.txt').write_text(traceback.format_exc())
        raise
