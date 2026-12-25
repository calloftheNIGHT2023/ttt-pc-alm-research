from net import *
def codes():return {k:sha(DIR/k) for k in ['batch.py','evaluate.py','audit.py','score.py']}
@torch.no_grad()
def lock():
    parent=verify_plan()
    assert check_prior()==get(OUT/'pre'/'freeze.json')['data']
    tr={};known={};stats={}
    for a in ALL:
        tr[a]=verify(OUT/a)
        assert get(OUT/a/'freeze.json')['pre']==parent
        hist=list(map(json.loads,(OUT/a/'steps.jsonl').read_bytes().splitlines()))
        assert len(hist)==96*len(list(names(a)))
        for row in hist:
            pair=row['key'].split('_')[1],row['j']
            assert known.setdefault(pair,row['batch'])==row['batch']
            assert math.isfinite(row['norm']) and abs(row['norm']-math.hypot(*row['gs']))<1e-10
        stats[a]=dict(steps=len(hist),over=sum(r['norm']>1 for r in hist),max=max(r['norm'] for r in hist),
                  seconds=sum(r['sec'] for r in hist)*96/len(hist))
    assert len(known)==192
    d=OUT/'lock';d.mkdir(exist_ok=False)
    x=loadset(PRE/'data'/'1218711.npz')
    batches=[spec(x,slice(i,i+64)) for i in range(0,len(x['Y']),64)]
    pred={};records={};winners={}
    for a in ALL:
        for seed,init,key in names(a):
            net=restore(a,seed,init)
            p=torch.cat([net(sp,a) for sp in batches])
            assert torch.isfinite(p).all()
            pred[key]=p.numpy()
            records[key]=dict(loss=bitloss(p,torch.tensor(x['Y'])).item(),hash=sha(modelname(a,key)))
        for s in SEEDS:winners[f'{a}_{s}']=min([k for seed,_,k in names(a) if seed==s],key=lambda k:records[k]['loss'])
        print('dev',a,flush=True)
    np.savez_compressed(d/'dev.npz',**pred)
    write(d/'selection.json',dict(utc=now(),parent=parent,sha=codes(),records=records,win=winners,stats=stats,train=tr))
    seal(d)
def query():
    import pyarrow as pa
    parent=verify(OUT/'lock')
    assert codes()==get(OUT/'lock'/'selection.json')['sha']
    a=CACHE/'cifar10-test.arrow'
    assert sha(a)==HASH['test']
    permutation=np.random.default_rng(1218721).permutation(10000)
    for j,k in enumerate([PRE,LAST]):
        with np.load(k/'queries'/'input.npz') as z:np.testing.assert_array_equal(z['ids'],permutation[2048*j:2048*j+2048])
    d=OUT/'queries';d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),parent=parent,source=HASH['test']))
    table=pa.ipc.open_stream(pa.memory_map(str(a))).read_all()
    q=[data('test',table,x,1218901+i) for i,x in enumerate(permutation[4096:6144].reshape(2,-1))]
    np.savez(d/'input.npz',**{k:np.concatenate([a[k] for a,b in q]) for k in q[0][0]})
    np.save(d/'answers.npy',np.concatenate([b for a,b in q]))
    seal(d)
    print('sealed 2048 new images',flush=True)
@torch.no_grad()
def test(arm):
    l=get(OUT/'lock'/'selection.json')
    assert verify_plan()==l['parent'] and codes()==l['sha']
    assert get(OUT/'queries'/'freeze.json')['parent']==verify(OUT/'lock')
    assert verify(OUT/arm)==l['train'][arm]
    x=loadset(OUT/'queries'/'input.npz')
    d=OUT/('test_'+arm);d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),lock=sha(OUT/'lock'/'selection.json'),inp=sha(OUT/'queries'/'input.npz')))
    for seed,init,key in names(arm):
        assert sha(modelname(arm,key))==l['records'][key]['hash']
        model=restore(arm,seed,init)
        pars={k:v.numpy().tolist() for k,v in model.named_parameters()}
        times=[];vals={}
        def save(prefix,p,t):
            def put(k,v):vals.setdefault(prefix+k,[]).append(v.numpy())
            put('p',p)
            for k,v in t.items():
                if k in ['P','path'] or (prefix and k in ['ratio','active']):continue
                put(k,v)
        for start in range(0,2048,64):
            sp=spec(x,slice(start,start+64))
            tick=time.perf_counter()
            r=model(sp,arm)
            times.append(time.perf_counter()-tick)
            p,t=model(sp,arm,True)
            torch.testing.assert_close(p,r,atol=1e-11,rtol=0.)
            save('',p,t)
            if arm=='Joint':
                for ab in SWAPS:
                    g,y=model(sp,ab,True,t['path'])
                    if ab!='Reset':torch.testing.assert_close(t['p4'],y['p4'],atol=1e-12,rtol=0.)
                    save(ab+'_',g,y)
        store={k:np.concatenate(v) for k,v in vals.items()}
        assert all(np.isfinite(v).all() for v in store.values())
        np.savez(d/(key+'.npz'),**store)
        write(d/(key+'.json'),dict(params=pars,times=times))
        print(key,flush=True)
    seal(d)
if __name__=='__main__':dict(lock=lock,query=query,test=test)[sys.argv[1]](*sys.argv[2:])
