from model import *
def codes():
    return {k:sha(DIR/k) for k in ['dispatch.py','infer.py','replay.py','metrics.py']}
def traincheck():
    assert check_prior()==get(OUT/'freeze'/'plan.json')['data']
    root=verify_code()
    h={}
    ref={(a['seed'],a['j']):a['hash'] for a in map(json.loads,(PRE/'Full'/'steps.jsonl').read_bytes().splitlines())}
    for arm in TRAIN:
        h[arm]=verify(OUT/arm)
        assert get(OUT/arm/'freeze.json')['parent']==root
        rows=list(map(json.loads,(OUT/arm/'steps.jsonl').read_bytes().splitlines()))
        assert len(rows)==384
        for a in rows:
            assert a['hash']==ref[a['seed'],a['j']]
            assert abs(a['norm']-math.hypot(*a['g']))<1e-10
    return h
@torch.no_grad()
def dev():
    h=traincheck()
    d=OUT/'selection';d.mkdir(exist_ok=False)
    x=loadset(PRE/'data'/'1218711.npz')
    res={};saved={}
    for arm in ALL:
        for seed,init,key in names(arm):
            model=make(arm,seed,init)
            prob=torch.cat([model(spec(x,slice(i,i+64)),arm) for i in range(0,len(x['Y']),64)])
            assert torch.isfinite(prob).all()
            ref=bitloss(prob,torch.tensor(x['Y'])).item()
            saved[key]=prob.numpy()
            res[key]=dict(loss=ref,sha=sha(ck(arm,seed,init)))
        print(arm,flush=True)
    win={f'{arm}_{s}':min([f'{arm}_{s}_{i}' for i in modes(arm)],key=lambda k:res[k]['loss']) for arm in ALL for s in SEEDS}
    np.savez_compressed(d/'val.npz',**saved)
    write(d/'lock.json',dict(utc=now(),sha=codes(),train=h,pre=verify_code(),records=res,win=win))
    seal(d)
def query():
    import pyarrow as pa
    parent=verify(OUT/'selection')
    assert get(OUT/'selection'/'lock.json')['sha']==codes()
    d=OUT/'queries';d.mkdir(exist_ok=False)
    a=CACHE/'cifar10-test.arrow'
    assert sha(a)==HASH['test']
    write(d/'freeze.json',dict(utc=now(),parent=parent,hash=HASH['test']))
    table=pa.ipc.open_stream(pa.memory_map(str(a))).read_all()
    ids=np.random.default_rng(1218721).permutation(len(table))
    with np.load(PRE/'queries'/'input.npz') as z:assert np.array_equal(ids[:2048],z['ids'])
    chunk=ids[2048:4096].reshape(2,1024)
    tasks=[data('test',table,i,1218801+j) for j,i in enumerate(chunk)]
    np.savez(d/'input.npz',**{k:np.concatenate([a[k] for a,b in tasks]) for k in tasks[0][0]})
    np.save(d/'answers.npy',np.concatenate([b for a,b in tasks]))
    seal(d)
    print('new 2048 disjoint tasks',flush=True)
@torch.no_grad()
def test(arm):
    sel=get(OUT/'selection'/'lock.json')
    assert verify_code()==sel['pre'] and sel['sha']==codes()
    assert verify(OUT/'selection')==get(OUT/'queries'/'freeze.json')['parent']
    d=OUT/('test_'+arm);d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),parent=sha(OUT/'selection'/'lock.json'),input=sha(OUT/'queries'/'input.npz')))
    x=loadset(OUT/'queries'/'input.npz')
    for seed,init,key in names(arm):
        assert sha(ck(arm,seed,init))==sel['records'][key]['sha']
        model=make(arm,seed,init)
        params={k:v.numpy().tolist() for k,v in model.named_parameters()}
        store={}
        def save(k,p,h):
            def add(n,z):store.setdefault(k+n,[]).append(z.numpy())
            add('p',p)
            for n,a in h.items():
                if n=='path':continue
                if n=='compression':
                    add(n,a.sum(1))
                else:add(n,a)
        tt=[]
        for i in range(0,2048,64):
            sp=spec(x,slice(i,i+64))
            start=time.perf_counter()
            raw=model(sp,arm)
            tt.append(time.perf_counter()-start)
            p,h=model(sp,arm,trace=True)
            torch.testing.assert_close(raw,p,rtol=0.,atol=1e-12)
            save('',p,h)
            for other in forks(arm):
                u,g=model(sp,other,trace=True,path=h['path'])
                if other!='Reset':torch.testing.assert_close(h['p4'],g['p4'],rtol=0.,atol=1e-12)
                save(other+'_',u,g)
        z={k:np.concatenate(v) for k,v in store.items()}
        assert all(np.isfinite(a).all() for a in z.values())
        np.savez(d/(key+'.npz'),**z)
        write(d/(key+'.json'),dict(params=params,times=tt))
        print(key,flush=True)
    seal(d)
if __name__=='__main__':dict(dev=dev,query=query,test=test)[sys.argv[1]](*sys.argv[2:])
