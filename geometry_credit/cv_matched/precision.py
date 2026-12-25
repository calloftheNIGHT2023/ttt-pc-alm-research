"""Predeclared sensitivity test. Replay original float32 credit ports without spectral acceleration."""
import run
from pathlib import Path
import sys, time, math, numpy as np, torch, json
from scipy.special import softmax

def ports_pair(source):
    assert run.sha(source)==run.SHA['ports']
    text=source.read_text(encoding='utf-8')
    # One surgical intervention. Reset the buffer immediately before the local step.
    pattern="            pred=torch.einsum('bnd,bd->bn',K,w)"
    assert text.count(pattern)==1
    fs={}
    for key,reset in [('full',False),('reset',True)]:
        ns={}
        edited=text if not reset else text.replace(pattern,"            lam=zero\n"+pattern)
        exec(compile(edited,str(source),'exec'),ns)
        fs[key]=ns['forward']
    return fs

def main(C,O):
    start=time.perf_counter()
    pre=O/'confirm'
    assert run.get(pre/'audit.json')['audit']=='passed'
    root=O/'precision'
    root.mkdir(exist_ok=False)
    run.write(root/'manifest.json',dict(source=run.sha(Path(__file__)),protocol=run.sha(Path(__file__).with_name('PRECISION.md')),
         reference=run.sha(pre/'predictions.json'),original=run.SHA['ports'],device='cpu',time=run.now()))
    B,X,states=run.data(C,True)
    P=run.paths(C)
    ns,orig=run.native(P,B)
    methods=ports_pair(P['ports'])
    nets={}
    for seed in run.SEEDS:
        nets[seed]=ns['TTT']('pcalm_prox',fixed=B)
        nets[seed].load_state_dict(states[seed])
        nets[seed].eval().requires_grad_(False)
    recs=[r for r in run.get(pre/'predictions.json')['records'] if r['n']==128]
    assert len(recs)==32
    checked={}
    history=[]
    for record in recs:
        if record['batch']==0:g,h=run.gen(record['seed'],128)
        a,y,q,answer=ns['sample'](8,128,64,X,g)
        initials=[ns['w_init'](8,h) for _ in range(32)]
        key=record['prefix']
        with np.load(pre/(key+'_support.npz')) as d:
            for x,tag in zip([a@B.T,y,q@B.T,torch.stack(initials,-1)],['K','y','Q','W']):
                assert np.array_equal(x.numpy(),d[tag])
        del answer
        out={}
        for seed in run.SEEDS:
            if not history:
                p=nets[seed](a,y,q,initials[0])
                alt=methods['full'](nets[seed],a,y,q,initials[:1],'11')[0][:,:,0]
                checked[seed]=float((p-alt).abs().max())
                assert checked[seed]<=1e-5
            for tag,fn in methods.items():
                assert time.perf_counter()-start<1800
                raw,r,_=fn(nets[seed],a,y,q,initials,'11')
                pooled=(raw*torch.softmax(-4*(r/r.min(1,keepdim=True).values.clamp_min(1e-12)-1),dim=1)[:,None,:]).sum(-1)
                assert torch.isfinite(pooled).all()
                for suffix,t in [('raw',raw),('r',r),('pred',pooled)]:
                    out[f'{seed}_{tag}_{suffix}']=t.numpy()
        path=root/(key+'.npz')
        np.savez(path,**out)
        history.append(dict(prefix=key,digest=run.sha(path)))
        if len(history)%4==0:
            run.status(root,stage='predict',batches=len(history),elapsed=time.perf_counter()-start)
            print('fp32',len(history),'/',len(recs),round(time.perf_counter()-start,1),flush=True)
    run.write(root/'predictions.json',dict(time=run.now(),records=history,native_error=checked))
    summary={}
    for seed in run.SEEDS:
        errs={s:[] for s in methods}
        ref={s:[] for s in methods}
        abserr={s:[] for s in methods}
        error=0.
        for r,rec in zip(history,recs):
            name=r['prefix']
            path=root/(name+'.npz')
            assert run.sha(path)==r['digest']
            target=pre/(name+'_answer.npy')
            assert run.sha(target)==rec['target']
            y=np.load(target)
            with np.load(path) as d,np.load(pre/f'{name}_{seed}_soft.npz') as baseline:
                for tag in methods:
                    raw=d[f'{seed}_{tag}_raw'].astype(float)
                    var=d[f'{seed}_{tag}_r'].astype(float)
                    p=d[f'{seed}_{tag}_pred'].astype(float)
                    independent=(raw@softmax(-4*var/var.min(1,keepdims=True).clip(1e-12),axis=1)[:,:,None])[:,:,0]
                    error=max(error,float(np.max(np.abs(independent-p))))
                    pm=baseline[tag+'-mu__s100']
                    mse=lambda t:np.mean((y-t)**2,axis=1)/np.maximum(np.var(y,axis=1,ddof=1),1e-8)
                    errs[tag].extend(mse(p))
                    ref[tag].extend(mse(pm))
                    abserr[tag].extend(np.abs(pm-p).max(1))
        a,b=[np.array(errs[s]) for s in ('reset','full')]
        c,d=[np.array(ref[s]) for s in ('reset','full')]
        assert error<1e-5
        summary[seed]=dict(float32=[float(b.mean()),float(a.mean())],float64=[float(d.mean()),float(c.mean())],
            delta32=float((a-b).mean()),delta64=float((c-d).mean()),
            direction_agreement=float(np.mean(np.sign(a-b)==np.sign(c-d))),max_readout_error=error,
            max_prediction_drift={s:float(max(x)) for s,x in abserr.items()},
            median_prediction_drift={s:float(np.median(x)) for s,x in abserr.items()})
        np.savez(root/f'deltas_{seed}.npz',fp32=a-b,fp64=c-d)
    run.write(root/'audit.json',dict(summary=summary,hash=run.sha(root/'predictions.json'),native=checked,
                                   seconds=time.perf_counter()-start))
    run.status(root,stage='completed',seconds=time.perf_counter()-start)
    print(summary,flush=True)
if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]),Path(sys.argv[2]))
