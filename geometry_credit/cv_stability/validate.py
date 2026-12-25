from fit import CONDITIONS,METHODS,freeze
from gate import unroll
from common import *
from anchored import anchored
def source():
    return {k:sha(HERE/k) for k in ['validate.py','score.py','predict.py','gate.py','fit.py','common.py','PROTOCOL.md','ANCHOR.md','anchored.py','replay.py','REPLAY.md']}
def run(C,root):
    d=root/'validation'
    d.mkdir(exist_ok=False)
    tr=root/'train'
    verify(tr)
    hist=prior(C)
    assert get(tr/'freeze.json')['config']==freeze(hist,tr)
    verify(BASE/'validation')
    oldlock=get(BASE/'validation'/'lock.json')
    assert oldlock['train_manifest']==sha(hist/'manifest.json')
    B=old.checked(old.paths(C),'basis')['basis']
    X=old.checked(old.paths(C),'train')[40000:]
    st=old.gen(1218111,128)
    batches=[unpack(X,B,128,st) for _ in range(12)]
    chosen={}
    per={}
    errors=[]
    source_hash=source()
    write(d/'start.json',dict(utc=now(),sha=source_hash))
    for seed in S:
        anchor=root/f'anchor{seed}'
        verify(anchor)
        for k,v in get(anchor/'freeze.json')['sha'].items():assert sha(HERE/k)==v
        for condition in ['native',*CONDITIONS,'anchor']:
            trdir=hist if condition=='native' else (anchor if condition=='anchor' else tr)
            short=f'{seed}_' if condition=='native' else f'{seed}_{condition}_'
            for name in METHODS:
                mid=f'{seed}_{condition}_{name}'
                known=oldlock['chosen'][f'{seed}_{name}']
                opts={}
                start=time.perf_counter()
                for init in ['flat','pulse']:
                    for j in [48,96,144,192]:
                        fn=f'{short}{name}_{init}_{j:03}.pt'
                        if not (trdir/fn).exists():
                            assert condition!='native' and get(trdir/'failures.json')
                            continue
                        m=checkpoint(trdir/fn)
                        scores=[]
                        for sp,y,Y in batches:
                            p=anchored(m,sp,y,int(name=='Full')) if condition=='anchor' else unroll(m,sp,y,int(name=='Full'),'native' if condition=='native' else 'r2')
                            scores.append(loss(p,Y))
                        val=torch.cat(scores).numpy()
                        assert np.isfinite(val).all()
                        per[fn]=val
                        opts[fn]=val.mean()
                        if condition=='native':
                            err=abs(opts[fn]-known['all'][fn][3])
                            assert err<1e-10,(fn,err)
                            errors.append(err)
                if not opts:raise RuntimeError(f'Missing entire training arm {mid}')
                win=min(opts,key=opts.get)
                if condition=='native':assert win==known['file'] and sha(trdir/win)==known['hash']
                chosen[mid]=dict(file=win,sha=sha(trdir/win),means=opts,seconds=time.perf_counter()-start)
                print(win,round(opts[win],6),round(chosen[mid]['seconds'],2),flush=True)
    np.savez(d/'validation.npz',**per)
    assert source_hash==source()
    write(d/'lock.json',dict(utc=now(),models=chosen,sha=source_hash,train=sha(tr/'manifest.json'),old=sha(hist/'manifest.json'),
        anchor={str(seed):sha(root/f'anchor{seed}'/'manifest.json') for seed in S},
        old_valid=sha(BASE/'validation'/'lock.json'),old_max_error=max(errors)))
    seal(d)
if __name__=='__main__':
    with torch.no_grad():run(*map(Path,sys.argv[1:]))
