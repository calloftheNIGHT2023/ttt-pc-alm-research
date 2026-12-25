"""Each stage uses a new directory. Run with the local archive path as first argument."""
import sys,time,json,math,traceback,platform
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cv_matched'))
import run as old
from solver import Solver, torch
import numpy as np
torch.set_grad_enabled(True)
from run import sha,now,get,write
S=[1218101,1218102]
MODES=['Full','Reset']
def inputs(C):
    return {str(p.name):sha(p) for p in [HERE/'PROTOCOL.md',HERE/'solver.py',HERE/'train.py',Path(old.__file__),Path(old.k.__file__)]}|{i:old.SHA[i] for i in ('native','ports','basis','train','test')}
def unpack(X,B,n,streams,fp32=False):
    K,y,Q,W,T,ids=old.batch(X,B,n,streams)
    sp=old.k.spectral(K,Q,W)[:4]
    if fp32: return tuple(x.float() for x in sp),y.float(),T.float()
    return sp,y,T
def loss(pred,T):
    return (pred-T).square().mean(1)/T.var(1).clamp_min(1e-8)
def witness():
    # Four distinct starts, plus a dense deterministic check of the stated rectangle.
    x,y=torch.meshgrid(torch.linspace(.09,.11,21,dtype=torch.double),torch.linspace(.99,1.01,21,dtype=torch.double),indexing='ij')
    w=torch.stack([x.flatten(),y.flatten()]).unsqueeze(0)
    I=torch.eye(2,dtype=torch.double)[None]
    Q=torch.tensor([[[1.,1.],[1.,-1.]]],dtype=torch.double)
    m=Solver(steps=2).double()
    m.phi[1]=math.log(.01)
    m.phi[2]=-100.
    m.phi[4]=-100.
    betas=torch.tensor([8.,0.],dtype=torch.double)[:,None,None,None].expand(-1,1,1,w.shape[-1])
    out={}
    for keep in (0,1):
        _,rec=m((I,Q,w,torch.ones(1,2,1,dtype=torch.double)),torch.ones(1,2,dtype=torch.double),keep,replay=betas,trace=True)
        raw=rec['raw'][0]
        err=(raw-torch.tensor([[0.],[2.]])).square().mean(0)
        bad=(raw-torch.tensor([[2.],[0.]])).square().mean(0)
        out[str(keep)]=dict(min=float(err.min()),max=float(err.max()),reverse_min=float(bad.min()),reverse_max=float(bad.max()))
    assert out['0']['min']>=1 and out['1']['max']<.4 and out['0']['reverse_max']<out['1']['reverse_min']
    return out
def check(C,B,X):
    ns,_=old.native(old.paths(C),B)
    n=128
    A,Y,Q,T=ns['sample'](8,n,64,X,old.gen(1218100,n)[0])
    streams=old.gen(1218100,n)
    W=torch.stack([ns['w_init'](8,streams[1]) for _ in range(32)],-1)
    K,y,q,w,t,_=old.batch(X,B,n,old.gen(1218100,n))
    assert all(torch.equal(i,j.double()) for i,j in zip((K,y,q,w,t),(A@B.T,Y,Q@B.T,W,T)))
    ns['args'].K=10
    net=ns['TTT']('pcalm_prox',fixed=B).double()
    M=Solver(steps=10).double()
    with torch.no_grad():
        torch.set_default_dtype(torch.float64)
        try: ref=net(A.double(),Y.double(),Q.double(),W[:,:,0].double())
        finally: torch.set_default_dtype(torch.float32)
        sp=old.k.spectral(A.double()@B.double().T,Q.double()@B.double().T,w[:,:,:1])
        _,diag=M(sp,y,1,replay=M.phi[0].exp().expand(10,8,1,1),trace=True)
        native=(ref-diag['raw'][:,:,0]).abs().max().item()
        assert native<1e-8,native
        ex=witness()
        sp=old.k.spectral(K,q,w)
        errors={}
        for keep in [0,1]:
            M=Solver('pulse').double()
            M.phi[-1]=math.log(4.)
            r=old.k.run(sp,y,old.k.parameters(net.state_dict()),'soft','full' if keep else 'reset','period_10')
            beta=M.phi[0].exp()+sp[3].mean(1,keepdim=True).unsqueeze(0)*torch.tensor([10.*(j%10==0) for j in range(100)])[:,None,None,None]
            pr,di=M(sp,y,keep,replay=beta.expand(-1,-1,-1,32),trace=True)
            errors[str(keep)]=(r['s100']-pr).abs().max().item()
            assert errors[str(keep)]<1e-6,errors
            if keep==0: first=di['first']
            else: assert torch.equal(first,di['first'])
    gradient={}
    for keep in [0,1]:
        M=Solver('pulse',steps=7).double()
        # Interior coefficients stress both support feedback paths.
        with torch.no_grad():
            M.table[1:,0]=-3.
            M.table[:,1:]=.1
        def obj():return loss(M(sp,y,keep),t).mean()
        obj().backward()
        for name,v,idx in [('time',M.table,(0,0)),('state',M.table,(3,1)),('diff',M.table,(3,2)),('inverse',M.phi,1),('weights',M.phi,7)]:
            with torch.no_grad():
                ad=float(v.grad[idx])
                base=float(v[idx])
                v[idx]=base+1e-5
                hi=obj().item()
                v[idx]=base-1e-5
                lo=obj().item()
                v[idx]=base
                fd=(hi-lo)/2e-5
                assert abs(fd-ad)<2e-6 and abs(ad)>1e-12,(keep,name,ad,fd)
                gradient[str(keep)+name]=[ad,fd]
    return dict(native=native,replay100=errors,gradient=gradient,witness=ex)

def files(d):
    return {p.name:sha(p) for p in sorted(d.iterdir()) if p.is_file() and p.name!='manifest.json'}
def train(C,root):
    root.mkdir(parents=True,exist_ok=False)
    try:
        P=old.paths(C)
        B=old.checked(P,'basis')['basis']
        X=old.checked(P,'train')[:40000]
        assert X.shape==(40000,1024)
        write(root/'freeze.json',dict(utc=now(),sha=inputs(C),torch=torch.__version__,python=sys.version,host=platform.machine(),threads=torch.get_num_threads()))
        checks=check(C,B,X)
        write(root/'replay.json',checks)
        print('PASS',checks['native'],checks['replay100'],checks['witness'],flush=True)
        log=root/'steps.jsonl'
        for seed in S:
            for init in ['flat','pulse']:
                streams=old.gen(seed,128)
                models=[Solver(init) for _ in MODES]
                opts=[torch.optim.Adam(m.parameters(),lr=.02) for m in models]
                started=time.perf_counter()
                for j in range(1,193):
                    sp,y,t=unpack(X,B,128,streams,True)
                    for k in [j%2,1-j%2]:
                        m,opt=models[k],opts[k]
                        t0=time.perf_counter()
                        opt.zero_grad(set_to_none=True)
                        obj=loss(m(sp,y,1-k),t).mean()
                        obj.backward()
                        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                        opt.step()
                        row=dict(seed=seed,init=init,mode=MODES[k],step=j,nmse=obj.item(),grad=float(grad),wall=time.perf_counter()-t0)
                        with log.open('a',encoding='utf8') as f: print(json.dumps(row,allow_nan=False),file=f)
                        if j%48==0:
                            torch.save(m.state_dict(),root/f'{seed}_{MODES[k]}_{init}_{j:03}.pt')
                    if j%24==0: print(seed,init,j,round(time.perf_counter()-started,2),flush=True)
        assert get(root/'freeze.json')['sha']==inputs(C)
        write(root/'manifest.json',dict(utc=now(),sha=files(root)))
    except Exception:
        (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
if __name__=='__main__':
    train(*map(Path,sys.argv[1:]))
