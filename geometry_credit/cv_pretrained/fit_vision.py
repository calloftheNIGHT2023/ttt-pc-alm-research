from base import *
def fitcode():return source()|code(['fit_vision.py','../cv_stability/replay.py'])
def geometry(K):
    G=K.mT@K
    v=torch.linalg.eigvalsh(G)
    q=v/(v+v.mean(1,keepdim=True))
    return torch.stack([v[:,-1]/v[:,0],q.sum(1),q[:,-1],v[:,0],v[:,-1]],1)
def check_formula(F,bat):
    from replay import measure
    from gate import cap
    ids,W,y,Y,b,_=bat
    K=F['raw'][ids][:,:128]
    Q=F['raw'][ids][:,128:]
    K2=F['white'][ids][:,:128]
    Q2=F['white'][ids][:,128:]
    scale=F['scale'][None,:,None]
    out={'target_error':((Q2@(b*scale)).abs().squeeze(-1)-Y).abs().max().item()}
    assert out['target_error']<1.e-10
    # Direct solves with transported penalties and common scalar schedules.
    v=W[:,:,:2]
    u=v*scale
    I=torch.eye(64,dtype=v.dtype)
    h1=h2=0.
    e=[]
    for j in range(100):
        def step(M,w,h,metric):
            z=M@w
            r=(z.abs()-y[:,:,None]).square().mean(1,keepdim=True)
            a=z-h
            tar=y[:,:,None]
            pos=((2*tar+a)/3).clamp_min(0)
            neg=((-2*tar+a)/3).clamp_max(0)
            def energy(t):return (t.abs()-tar).square()+.5*(t-a).square()
            act=neg+(pos-neg)*torch.sigmoid((energy(neg)-energy(pos))/(r+1e-6))
            act=cap(act,a,r,tar.square().mean(1,keepdim=True)+1e-6,'r2')
            hn=(act-a)/(1+r)
            p=128*(11 if j%10==0 else 1)
            wnew=torch.linalg.solve(M.mT@M+(p+.01)*metric,M.mT@(act+hn)+p*(metric@w))
            return wnew,hn
        v,h1=step(K,v,h1,I)
        u,h2=step(K2,u,h2,I/scale.square())
        e.append(float((Q@v-Q2@u).abs().max()))
    out['transport_max']=max(e)
    assert max(e)<1.e-4,e[-1]
    for geo in GEOS:
        sp,y,Y=inputs(F,geo,bat)
        m=Solver().double()
        with torch.no_grad():
            v=anchored(m,sp,y,0)
            z=unroll(m,sp,y,0,'r2')
            z2=anchored(m,sp,y,0,anchor=False)
            assert torch.equal(z,z2)
            m1=Solver(steps=1).double()
            assert torch.equal(anchored(m1,sp,y,0),anchored(m1,sp,y,1))
        for keep in (0,1):
            rec=measure(m,sp,y,Y,keep,'anchor')
            out[f'{geo}_{keep}']=[rec['grad'],rec['nmse']]
        for arm in ARMS:
            m=Solver('pulse',steps=7).double()
            def obj():return loss(infer(m,sp,y,arm),Y).mean()
            obj().backward()
            for label,t,k in [('c',m.phi,1),('time',m.table,(0,0)),('feedback',m.table,(3,1)),('leak',m.phi,2)]:
                ad=t.grad[k].item()
                with torch.no_grad():
                    base=t[k].item()
                    t[k]=base+1e-7
                    hi=obj().item()
                    t[k]=base-1e-7
                    lo=obj().item()
                    t[k]=base
                fd=(hi-lo)/2e-7
                assert abs(fd-ad)<1.e-5,(geo,arm,label,ad,fd)
                out[geo+'_'+arm+'_'+label]=[ad,fd]
    return out
def preflight():
    d=ROOT/'preflight'
    d.mkdir(exist_ok=False)
    F=features('train')
    write(d/'freeze.json',dict(utc=now(),sha=fitcode(),features=sha(ROOT/'features'/'manifest.json')))
    bat=batch(F,streams(1218300))
    info=check_formula(F,bat)
    write(d/'check.json',info)
    seal(d)
    print('pass',info['transport_max'],info['target_error'],flush=True)
def armfit(geo,arm):
    verify(ROOT/'preflight')
    assert get(ROOT/'preflight'/'freeze.json')['sha']==fitcode()
    assert geo in GEOS and arm in ARMS
    d=ROOT/(geo+'_'+arm)
    d.mkdir(exist_ok=False)
    F=features('train')
    write(d/'freeze.json',dict(utc=now(),sha=fitcode(),geo=geo,arm=arm,threads=torch.get_num_threads()))
    failures=[]
    for seed in SEEDS:
        for init in ['flat','pulse']:
            st=streams(seed)
            m=Solver(init)
            opt=torch.optim.Adam(m.parameters(),lr=.02)
            tic=time.perf_counter()
            for j in range(1,193):
                bat=batch(F,st)
                dig=hashlib.sha256()
                for v in bat[:4]:dig.update(v.numpy().tobytes())
                sp,y,Y=inputs(F,geo,bat,True)
                start=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                pred=infer(m,sp,y,arm)
                obj=loss(pred,Y).mean()
                obj.backward()
                grad=vec(m)
                norm=grad.norm()
                if not torch.isfinite(norm) or not torch.isfinite(obj):
                    failures.append(dict(seed=seed,init=init,step=j,grad=str(float(norm)),nmse=str(obj.item())))
                    write(d/f'failure_{seed}_{init}.json',failures[-1])
                    break
                opt.step()
                row=dict(seed=seed,init=init,step=j,nmse=obj.item(),grad=norm.item(),
                         seconds=time.perf_counter()-start,input_hash=dig.hexdigest(),phi=grad[-8:].tolist(),
                         table=grad[:-8].norm().item())
                with (d/'steps.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
                if j%48==0:
                    torch.save(m.state_dict(),d/f'{seed}_{init}_{j:03}.pt')
                    print(geo,arm,seed,init,j,round(time.perf_counter()-tic,1),flush=True)
    write(d/'failures.json',failures)
    seal(d)
if __name__=='__main__':
    if len(sys.argv)==1:preflight()
    else:armfit(sys.argv[1],sys.argv[2])
