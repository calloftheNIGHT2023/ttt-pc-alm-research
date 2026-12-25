"""Reproducible local run. Outputs are write-once, split by stage."""
import kernel as k
import torch, json, argparse, time, hashlib, os, sys, traceback, shutil, ast, math
import numpy as np
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/'work/lifted_credit/exp_pr_ttt.py'
SHA={'native':'475b118493773bcebc0d681786fe0b07f654c452fc1102f9a955b6b632f1bb9f',
     'ports':'fba908711f896c7151579d47a8da0e10fa36be4992790840399ad9bdde4b669e',
     'basis':'66053731cd6fbaa73152f50100ec5355a01dad00db916480428a1aa885b2bc0b',
     'train':'494deca17b8261ce62bd3dbeaadc7e61b65e279af4d7aa22318932afed2de243',
     'test':'68995cfa3f70712abb20d6bef8ff25c169f82ef611cfe9f9d9fb9a3ec9da5374',
     '101301':'a31d8382d43fb88b1a003308c8db0eba6f4c2816b2f1069a1039ce674e9ed104',
     '101302':'58996a22a1d50c1cb37bec5a815cb0e0383d055db70ebb63d77bfdfd1a5e78a5'}
SEEDS=['101301','101302']
N=[128,192]
clock=time.perf_counter
def now():return datetime.now(timezone.utc).isoformat()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def write(p,j):
    with p.open('x',encoding='utf-8') as f: json.dump(j,f,indent=1,allow_nan=False)
def paths(C):
    pre=C/'cv_native_preflight_v3'
    return dict(native=SOURCE,ports=C/'cv_credit_paths.py',train=pre/'training_images.pt',
        test=C/'cv_confirmation_v1/test_images.pt',basis=pre/'pca_basis.pt')|{
          s:C/'cv_native_train_v1'/('seed'+s)/'checkpoint_step1000.pt' for s in SEEDS}
def checked(P,name):
    assert sha(P[name])==SHA[name],name
    return torch.load(P[name],weights_only=True,map_location='cpu')
def data(C,test):
    P=paths(C)
    B=checked(P,'basis')['basis']
    X=checked(P,'test' if test else 'train')
    if not test:X=X[40000:50000]
    assert X.shape==(10000,1024) and B.shape==(64,1024)
    states={}
    for s in SEEDS:
        cp=checked(P,s)
        assert cp['step']==1000 and cp['seed']==int(s)
        states[s]=cp['model_states']['pcalm_prox']
        assert torch.equal(B,states[s]['theta'])
    return B,X,states
def gen(s,n):
    return [torch.Generator().manual_seed(1000*s+n+off) for off in (0,100000000)]
def batch(X,B,n,streams):
    g,r=streams
    ids=torch.randint(len(X),(8,),generator=g)
    A=torch.randn(8,n+64,1024,generator=g)
    z=torch.einsum('bnp,bp->bn',A,X[ids])
    noisy=(z.abs()+.01*torch.randn(8,n+64,generator=g)).clamp_min(0)
    W=torch.stack([.1*torch.randn(8,64,generator=r)/math.sqrt(64) for _ in range(32)],-1)
    return (A[:,:n]@B.T).double(),noisy[:,:n].double(),(A[:,n:]@B.T).double(),W.double(),z[:,n:].abs().double(),ids

def native(P,basis):
    assert sha(P['native'])==SHA['native'] and sha(P['ports'])==SHA['ports']
    ns=dict(torch=torch,nn=torch.nn,np=np,math=math,m=64,P=1024,dt=torch.float32,dev='cpu',pca_basis=basis,
        args=SimpleNamespace(seed=101301,theta_init='pca',v3=True,g_init=1.,K=100,df_correct=False,prox_noise=False,snr_rule='none',sigma=.01))
    names={'TTT','sample','w_init','soft_activity','foldmean'}
    nodes=[i for i in ast.parse(P['native'].read_bytes()).body if isinstance(i,(ast.FunctionDef,ast.ClassDef)) and i.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(P['native']),'exec'),ns)
    ports={}
    exec(compile(P['ports'].read_bytes(),str(P['ports']),'exec'),ports)
    return ns,ports['forward']

def preflight(C,root):
    B,X,states=data(C,False)
    ns,ports=native(paths(C),B)
    errors={}
    def compare(a,b,key,tol):
        e=float((a-b).abs().max())
        errors[key]=max(errors.get(key,0),e)
        assert e<=tol,(key,e,tol)
    for n in N:
        g,r=gen(1217000,n)
        A,Y,Q,T=ns['sample'](8,n,64,X,g)
        W=torch.stack([ns['w_init'](8,r) for _ in range(32)],-1)
        K,y,q,w,truth,ids=batch(X,B,n,gen(1217000,n))
        for a,b in zip((K,y,q,w,truth),(A@B.T,Y,Q@B.T,W,T)):compare(a,b.double(),'input',0)
        for seed in SEEDS:
            net=ns['TTT']('pcalm_prox',fixed=B)
            net.load_state_dict(states[seed],strict=True)
            net.eval().requires_grad_(False)
            c=k.parameters(states[seed])
            ns['args'].K=100
            p=net(A,Y,Q,W[:,:,0])
            alt,_,_=ports(net,A,Y,Q,[W[:,:,0]],'11')
            compare(p,alt[:,:,0],'native_port100_fp32',1e-5)
            net.double()
            ns['args'].K=10
            # The legacy identity matrix uses the default dtype.
            torch.set_default_dtype(torch.float64)
            try:
                exact=net(A.double(),Y.double(),Q.double(),W[:,:,0].double())
            finally:
                torch.set_default_dtype(torch.float32)
            sp=k.spectral(A.double()@B.double().T,Q.double()@B.double().T,w[:,:,:1])
            compare(exact,k.run(sp,y,c,'soft','full','mu',10)['s10'],'native10_fp64',1e-8)
            sp=k.spectral(K,q,w[:,:,:2])
            soft=k.run(sp,y,c,'soft','full','mu')
            compare(p.double(),soft['r1'],'fp32_vs_double100_descriptive',float('inf'))
            for mode,name in [('full','mu'),('reset','mu'),('reset','rss_1'),('reset','tozero_10')]:
                result=k.run(sp,y,c,'hard',mode,name)
                u=w[:,:,:2]
                lam=torch.zeros_like(K@u)
                G=K.mT@K
                for j in range(100):
                    z=K@u
                    a=z-lam/2
                    act=ns['soft_activity'](y[:,:,None],a,2.)
                    # Ties for y=0 pose no sign ambiguity in the regression target.
                    lam=lam+2*(act-z)
                    mu=c['mu_pc']
                    scale=G.diagonal(dim1=1,dim2=2).mean(1)[:,None]
                    if name=='rss_1':mu=mu+scale*(((z.abs()-y[:,:,None])**2).mean(1)/y.square().mean(1)[:,None]).clamp(0,1)
                    elif name=='tozero_10':mu=scale*(10 if j==0 else 0)
                    mu=torch.broadcast_to(torch.as_tensor(mu,dtype=torch.float64),(8,2))
                    u=torch.linalg.solve(G[:,None]+mu[:,:,None,None]*torch.eye(64,dtype=torch.float64),
                        (K.mT@(act+lam/2)).mT.unsqueeze(-1)).squeeze(-1).mT
                    if mode=='reset':lam.zero_()
                    if j in [0,1,9,99]:
                        compare(u,sp[-1]@result[{0:'first',1:'second',9:'tenth',99:'last'}[j]],'hard_'+name,1e-8)
    print('native replay',errors,flush=True)
    write(root/'passed.json',dict(time=now(),errors=errors))

def variants(kind,selection,lock):
    collection=[('full','mu'),('reset','mu')]
    if kind=='soft':collection.append(('off','mu'))
    if selection:collection += [('reset',a) for a in k.MENU[1:]]
    else:
        collection += [('reset',a) for a in (lock['fixed'],lock['dynamic'])]
        collection += [('full',lock['dynamic'])]
    return list(dict.fromkeys(collection))

def status(root,**kwargs):
    (root/'state.tmp').write_text(json.dumps(dict(time=now(),pid=os.getpid(),**kwargs)),encoding='utf-8')
    (root/'status.json').with_name('state.tmp').replace(root/'status.json')

def fit(C,root,phase,started):
    sel=phase=='select'
    choices=None
    if not sel:
        lock=root.parent/'select'/'lock.json'
        assert get(lock.with_name('audit.json'))['selection_hash']==sha(lock)
        choices=get(lock)['choices']
        write(root/'selection_hash.json',dict(sha256=sha(lock),before_test=now()))
    B,X,states=data(C,not sel)
    cp={s:k.parameters(states[s]) for s in SEEDS}
    seeds=[1217101,1217102] if sel else [1217201,1217202]
    batches=8 if sel else 16
    records=[]
    for seed in seeds:
        for n in N:
            streams=gen(seed,n)
            for i in range(batches):
                assert clock()-started<1800
                prefix=f'{seed}_{n}_{i:02}'
                t0=clock()
                K,y,Q,W,truth,ids=batch(X,B,n,streams)
                t1=clock()
                spec=k.spectral(K,Q,W)
                t2=clock()
                ip=root/(prefix+'_support.npz')
                tp=root/(prefix+'_answer.npy')
                np.savez(ip,K=K.numpy(),y=y.numpy(),Q=Q.numpy(),W=W.numpy())
                np.save(tp,truth.numpy())
                del truth
                rec=dict(prefix=prefix,seed=seed,n=n,batch=i,input=sha(ip),target=sha(tp),ids=ids.tolist(),sample_s=t1-t0,
                         factor_s=t2-t1,files={})
                for outer in SEEDS:
                    for kind in ('hard','soft'):
                        key=f'{outer}/{n}/{kind}'
                        methods=variants(kind,sel,None if sel else choices[key])
                        values={}
                        times={}
                        series={}
                        if i%2:methods=methods[::-1]
                        for mode,name in methods:
                            label=mode+'-'+name
                            tick=clock()
                            yhat=k.run(spec,y,cp[outer],kind,mode,name)
                            times[label]=clock()-tick
                            assert all(torch.isfinite(z).all() for z in yhat.values()),(prefix,key,label)
                            if name=='mu' and mode!='off':series[mode]=yhat
                            for field,v in yhat.items():
                                if sel and field!='s100' and not (i==0 and field in ('first','second','tenth','last')): continue
                                if not sel and field in ('first','second','rhs','last','tenth','flip') and i!=0:continue
                                values[label+'__'+field]=v.numpy()
                        for field,v in k.obstruction(series['full'],series['reset'],cp[outer]['mu_pc']).items():
                            values['obstruction__'+field]=v.numpy()
                        file=root/f'{prefix}_{outer}_{kind}.npz'
                        np.savez(file,**values)
                        rec['files'][outer+'_'+kind]=dict(sha=sha(file),timings=times)
                records.append(rec)
                if len(records)%4==0:
                    size=sum(f.stat().st_size for f in root.glob('*'))
                    assert size<=4*1024**3
                    status(root,stage='predict',batches=len(records),seconds=clock()-started,bytes=size)
                    print(phase,len(records),'/',4*batches,'elapsed',round(clock()-started,2),flush=True)
    write(root/'predictions.json',dict(time=now(),records=records,params=cp))
    # The scorer is called only after the entire split's predictions are sealed.
    summary={}
    for rec in records:
        prefix=rec['prefix']
        target=torch.from_numpy(np.load(root/(prefix+'_answer.npy')))
        for tag in rec['files']:
            outer,kind=tag.split('_')
            key=f"{outer}/{rec['n']}/{kind}"
            cell=summary.setdefault(key,{})
            with np.load(root/f'{prefix}_{tag}.npz') as z:
                for field in z.files:
                    if not field.endswith('__s100'):continue
                    pred=torch.from_numpy(z[field])
                    error=(pred-target).square().mean(1)/target.var(1).clamp_min(1e-8)
                    cell.setdefault(field.split('__')[0],[]).extend(error.tolist())
    write(root/'scores.json',summary)
    if sel:
        choices={}
        for key,cell in summary.items():
            def best(names):
                return min(names,key=lambda v:float(np.mean(cell['reset-'+v])))
            choices[key]=dict(fixed=best(k.FIXED),dynamic=best(k.DYNAMIC),combined=best(k.MENU))
        write(root/'lock.json',dict(locked_utc=now(),choices=choices,scores=sha(root/'scores.json'),predictions=sha(root/'predictions.json')))
        print(choices,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['preflight','select','confirm'])
    parser.add_argument('closure',type=Path)
    parser.add_argument('dest',type=Path)
    opt=parser.parse_args()
    started=clock()
    root=opt.dest/opt.phase
    assert __debug__
    root.mkdir(parents=True,exist_ok=False)
    try:
        status(root,stage='starting')
        manifest={n:sha(HERE/n) for n in ['PROTOCOL.md','kernel.py','run.py']}
        meta=dict(source=manifest,inputs=SHA,torch=torch.__version__,numpy=np.__version__,device='cpu',threads=1,
            batch=8,starts=32,steps=100,n=N,phase=opt.phase,start=now())
        write(root/'manifest.json',meta)
        if opt.phase=='preflight':
            for n in manifest:shutil.copy2(HERE/n,root/n)
            preflight(opt.closure,root)
        else:
            assert get(root.parent/'preflight'/'manifest.json')['source']==manifest
            assert (root.parent/'preflight'/'passed.json').exists()
            fit(opt.closure,root,opt.phase,started)
        status(root,stage='completed',seconds=clock()-started)
    except Exception:
        status(root,stage='failed',error=traceback.format_exc(),seconds=clock()-started)
        raise

if __name__=='__main__':main()
