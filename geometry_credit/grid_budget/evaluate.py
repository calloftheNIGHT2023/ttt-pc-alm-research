from solver import *
def codes():return {k:sha(DIR/k) for k in ['evaluate.py','reference.py','score.py']}
def lock():
    pre=setup();data=verify(R/'data')
    h={};ref={};report={}
    for s in TR:
        with np.load(R/'data'/f'{s}.npz') as z:x=dict(z)
        for j in range(64):ref[s,j+1]=digest(x,slice(j*16,j*16+16))
    for a in ARMS:
        d=R/a
        h[a]=verify(d)
        assert get(d/'freeze.json')['data']==data
        hist=list(map(json.loads,(d/'train.jsonl').read_bytes().splitlines()))
        assert len(hist)==256
        for t,s,k in jobs(a):
            log=[z for z in hist if z['key']==k]
            assert [z['j'] for z in log]==list(range(1,65))
            for row in log:
                assert ref[s,row['j']]==row['batch']
                assert abs(math.hypot(*row['gs'])-row['norm'])<1e-10
            report[k]=dict(seconds=sum(z['sec'] for z in log),over=sum(z['norm']>1 for z in log),
                max=max(z['norm'] for z in log),hash=sha(d/(k+'.pt')))
    d=R/'lock';d.mkdir(exist_ok=False)
    write(d/'selection.json',dict(utc=now(),pre=pre,data=data,train=h,sha=codes(),report=report))
    seal(d)
def query():
    parent=verify(R/'lock')
    assert get(R/'lock'/'selection.json')['sha']==codes()
    d=R/'queries';d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),lock=parent,source=HASH['test']))
    table=source_table('test')
    ix=np.random.default_rng(1218721).permutation(10000)
    for j,n in enumerate(['dct_sign_20261218','dct_mixture_20261218','dct_joint_20261218_r1']):
        with np.load(DIR.parents[1]/'results'/n/'queries'/'input.npz') as z:np.testing.assert_array_equal(z['ids'],ix[2048*j:2048*j+2048])
    parts=[samples(table,ids,np.random.default_rng(1219011+j)) for j,ids in enumerate(ix[6144:6656].reshape(2,-1))]
    np.savez(d/'input.npz',**{k:np.concatenate([x[k] for x,_ in parts]) for k in parts[0][0]})
    np.save(d/'answers.npy',np.concatenate([t for _,t in parts]))
    seal(d);print('sealed inputs',flush=True)
def latency(call):
    call()
    times=[]
    for _ in range(7):
        t=time.perf_counter();call();times.append((time.perf_counter()-t)*1e3/16)
    return times
@torch.no_grad()
def predict():
    sel=get(R/'lock'/'selection.json')
    assert verify(R/'lock')==get(R/'queries'/'freeze.json')['lock']
    assert sel['pre']==setup() and sel['sha']==codes()
    d=R/'pred';d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),lock=sha(R/'lock'/'selection.json'),input=sha(R/'queries'/'input.npz')))
    with np.load(R/'queries'/'input.npz') as z:
        y=torch.tensor(z['y']);w=torch.tensor(z['w'])
    meta={}
    for a in ARMS:
        assert sel['train'][a]==verify(R/a)
        for task,s,k in jobs(a):
            net=load(a,k)
            pars={n:v.numpy().tolist() for n,v in net.named_parameters()}
            bench={}
            for steps in K:
                # Only the measured prefix matters. The same learned temperature at that budget is used.
                prefix=load(a,k)
                if a not in ['Closed','MultiClosed']:
                    prefix.table=nn.Parameter(prefix.table[:steps].clone(),requires_grad=False)
                bench[steps]=latency(lambda:prefix(y[:16],w[:16],a))
            meta[k]=dict(params=pars,ms=bench)
            val={}
            def put(n,v):val.setdefault(n,[]).append(v.numpy())
            for i in range(0,len(y),16):
                batch=y[i:i+16],w[i:i+16]
                if a=='PC':
                    p,path=net(*batch,a,trace=True)
                    for ab in ['Reset','Local']:
                        z=net(*batch,ab,path=path)
                        if ab=='Local':torch.testing.assert_close(z[0],p[0],atol=1e-12,rtol=0)
                        put(ab,z)
                else:p=net(*batch,a)
                put('native',p)
            store={n:np.concatenate(v,1) for n,v in val.items()}
            for v in store.values():assert v.shape==(5,512,12,12) and np.isfinite(v).all()
            np.savez(d/(k+'.npz'),**store)
            print(k,flush=True)
    baseline={'sumproduct':messages(y.numpy()),'sensor':expit(2*y.numpy())}
    np.savez(d/'baselines.npz',**baseline)
    write(d/'params.json',meta)
    seal(d)
if __name__=='__main__':lock();query();predict()
