from common_ret import *
def evalcode():
    return code()|{'eval_ret.py':sha(HERE/'eval_ret.py')}
def dev(arm):
    src=ROOT/arm
    verify(src)
    assert get(src/'freeze.json')['sha']==code()
    d=ROOT/('valid_'+arm)
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha=evalcode(),train=sha(src/'manifest.json')))
    F=features('valid')
    gen=streams(1218511)
    dataset=[batch(F,gen)[0] for _ in range(12)]
    target=torch.cat([a[2] for a in dataset])
    scores={};chosen={}
    for seed in SEEDS:
        groups={}
        for init in initset(arm):
            for j in [48,96,144,192]:
                file=f'{seed}_{init}_{j:03}.pt'
                m=ck(src/file)
                pred=torch.cat([m(sp,y,arm) for sp,y,Y in dataset])
                sc=torch.stack([acc(pred,target),torch.nn.functional.softplus(-pred*target).mean(1)],1).numpy()
                assert np.isfinite(sc).all()
                scores[file]=sc
                groups[file]=sc.mean(0).tolist()
        name=min(groups,key=lambda n:(-groups[n][0],groups[n][1]))
        chosen[f'{arm}_{seed}']=dict(file=name,sha=sha(src/name),all=groups)
        print(arm,name,groups[name],flush=True)
    np.savez(d/'scores.npz',**scores)
    write(d/'choices.json',chosen)
    seal(d)
def lock():
    models={};data={}
    for arm in ARMS:
        src=ROOT/arm
        d=ROOT/('valid_'+arm)
        verify(src);verify(d)
        rec=get(d/'freeze.json')
        assert rec['sha']==evalcode() and rec['train']==sha(src/'manifest.json')
        data[arm]=[rec['train'],sha(d/'manifest.json')]
        models.update(get(d/'choices.json'))
    d=ROOT/'lock'
    d.mkdir(exist_ok=False)
    write(d/'selection.json',dict(utc=now(),sha=evalcode(),sources=data,models=models))
    seal(d)
def data_test():
    d=ROOT/'queries'
    verify(ROOT/'lock')
    rec=get(ROOT/'lock'/'selection.json')
    assert rec['sha']==evalcode()
    d.mkdir(exist_ok=False)
    write(d/'open.json',dict(utc=now(),lock=sha(ROOT/'lock'/'selection.json')))
    F=features('test')
    tasks=[]
    for seed in [1218521,1218522]:
        g=streams(seed)
        tasks.extend(task(F,g) for _ in range(16))
    ids,w,y,Y=[torch.cat(v) for v in zip(*tasks)]
    x=F['raw'][ids]
    x=x-x[:,:128].mean(1,keepdim=True)
    np.save(d/'answers.npy',Y.numpy())
    np.savez(d/'input.npz',ids=ids.numpy(),w=w.numpy(),y=y.numpy(),K=x[:,:128].numpy(),Q=x[:,128:].numpy())
    seal(d)
def test(arm):
    verify(ROOT/'lock')
    verify(ROOT/'queries')
    rec=get(ROOT/'lock'/'selection.json')
    assert rec['sha']==evalcode()
    d=ROOT/('test_'+arm)
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),lock=sha(ROOT/'lock'/'selection.json'),inputs=sha(ROOT/'queries'/'manifest.json')))
    with np.load(ROOT/'queries'/'input.npz') as z:
        K,Q,W,y=[torch.from_numpy(z[k]) for k in ('K','Q','w','y')]
    models={}
    for seed in SEEDS:
        key=f'{arm}_{seed}'
        r=rec['models'][key]
        path=ROOT/arm/r['file']
        assert sha(path)==r['sha']
        models[key]=ck(path)
    out={};timings={}
    def put(n,v):out.setdefault(n,[]).append(v.numpy())
    def tick(n,t):timings.setdefault(n,[]).append(time.perf_counter()-t)
    for j in range(0,len(K),8):
        s=slice(j,j+8)
        t=time.perf_counter()
        sp=old.k.spectral(K[s],Q[s],W[s])[:4]
        tick('shared',t)
        for key,m in models.items():
            start=time.perf_counter()
            pred=m(sp,y[s],arm)
            tick(key,start)
            put(key,pred)
            if arm=='Full':
                rep,q=m(sp,y[s],arm,trace=True)
                torch.testing.assert_close(rep,pred)
                put(key+'_linear',q['lin'].squeeze(2))
                put(key+'_nohist',q['nohist'].squeeze(2))
                put(key+'_noproj',pred-q['extra'].squeeze(2))
                put(key+'_reset',m(sp,y[s],'Reset'))
                put(key+'_off',m(sp,y[s],arm,off=True))
                for k in ['basic','credit','orth','weights','tau','w']:put(key+'_'+k,q[k])
        if j%64==56:print(arm,j+8,flush=True)
    result={k:np.concatenate(v) for k,v in out.items()}
    assert all(np.isfinite(a).all() for a in result.values())
    for key,m in models.items():
        for k,v in m.named_parameters():result[key+'_'+k]=v.numpy()
    np.savez(d/'pred.npz',**result)
    write(d/'timing.json',timings)
    seal(d)
if __name__=='__main__':
    with torch.no_grad():{'dev':dev,'lock':lock,'data':data_test,'test':test}[sys.argv[1]](*sys.argv[2:])
