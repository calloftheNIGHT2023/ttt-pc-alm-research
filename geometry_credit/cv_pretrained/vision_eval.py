from fit_vision import *
def evalcode():return fitcode()|code(['vision_eval.py','audit_vision.py','queue_local.py'])
def dev(geo,arm):
    src=ROOT/(geo+'_'+arm)
    verify(src)
    assert get(src/'freeze.json')['sha']==fitcode()
    d=ROOT/('dev_'+geo+'_'+arm)
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),code=evalcode(),training=sha(src/'manifest.json')))
    F=features('valid')
    st=streams(1218311)
    batches=[inputs(F,geo,batch(F,st)) for _ in range(12)]
    allscores={}; picked={}
    for seed in SEEDS:
        options={}
        for init in ['flat','pulse']:
            for j in [48,96,144,192]:
                fn=f'{seed}_{init}_{j:03}.pt'
                if not (src/fn).exists():
                    assert get(src/'failures.json')
                    continue
                m=checkpoint(src/fn)
                vals=torch.cat([loss(infer(m,sp,y,arm),Y) for sp,y,Y in batches]).numpy()
                assert np.isfinite(vals).all()
                allscores[fn]=vals
                options[fn]=float(vals.mean())
        winner=min(options,key=options.get)
        picked[f'{geo}_{arm}_{seed}']=dict(fn=winner,sha=sha(src/winner),all=options)
        print(geo,arm,winner,options[winner],flush=True)
    np.savez(d/'tasks.npz',**allscores)
    write(d/'chosen.json',picked)
    seal(d)
def lock():
    d=ROOT/'validation'
    winners={}; checkpoints={}
    for geo in GEOS:
        for arm in ARMS:
            key=geo+'_'+arm
            tr=ROOT/key
            vd=ROOT/('dev_'+key)
            verify(vd);verify(tr)
            fr=get(vd/'freeze.json')
            assert fr['code']==evalcode() and fr['training']==sha(tr/'manifest.json')
            winners.update(get(vd/'chosen.json'))
            checkpoints[key]=sha(vd/'manifest.json')
    assert len(winners)==12
    d.mkdir(exist_ok=False)
    write(d/'lock.json',dict(utc=now(),sha=evalcode(),sources=checkpoints,models=winners))
    seal(d)
def nets(geo):
    verify(ROOT/'validation')
    lock=get(ROOT/'validation'/'lock.json')
    assert lock['sha']==evalcode()
    out={}
    for key,v in lock['models'].items():
        if not key.startswith(geo+'_'):continue
        folder=ROOT/key.rsplit('_',1)[0]
        assert sha(folder/v['fn'])==v['sha']
        out[key]=checkpoint(folder/v['fn'])
    return out
def predict(geo):
    models=nets(geo)
    assert get(ROOT/'test_features'/'freeze.json')['lock']==sha(ROOT/'validation'/'lock.json')
    F=features('test')
    d=ROOT/('pred_'+geo)
    d.mkdir(exist_ok=False)
    write(d/'open.json',dict(utc=now(),lock=sha(ROOT/'validation'/'lock.json'),code=evalcode()))
    timing={}
    for sem in [False,True]:
        batches=[]
        for seed in [1218321,1218322]:
            st=streams(seed)
            batches.extend([batch(F,st,sem) for _ in range(16)])
        kind='binary' if sem else 'amp'
        out={}
        def add(key,x):out.setdefault(key,[]).append(x.cpu().numpy().copy())
        np.save(d/(kind+'_answers.npy'),torch.cat([a[3] for a in batches]).numpy())
        # Remove training/answer targets and teacher information before inference.
        batches=[b[:3] for b in batches]
        for i,(ids,w,y) in enumerate(batches):
            K,Q=F[geo][ids].split([128,64],dim=1)
            t0=time.perf_counter()
            sp=old.k.spectral(K,Q,w)[:4]
            timing.setdefault('shared',[]).append(time.perf_counter()-t0)
            for k,v in [('ids',ids),('y',y),('W',w),('K',K),('Q',Q)]:add(k,v)
            if sem:
                avg=K.mean(1,keepdim=True)
                Ky=K-avg
                y0=y.mean(1,keepdim=True)
                beta=torch.linalg.solve(Ky.mT@Ky+torch.eye(64,dtype=K.dtype),Ky.mT@(y-y0).unsqueeze(2))
                add('linear',((Q-avg)@beta).squeeze(2)+y0)
            else:
                add('geometry',geometry(K))
                if geo=='white':transport=old.k.spectral(K,Q,w*F['scale'][None,:,None])[:4]
            names=list(models)
            for key in names[i%6:]+names[:i%6]:
                m=models[key]
                arm=key.split('_')[1]
                start=time.perf_counter()
                p,raw,rss,wt=infer(m,sp,y,arm,True)
                timing.setdefault(kind+key,[]).append(time.perf_counter()-start)
                for n,v in [('pred',p),('chains',raw),('rss',rss),('wt',wt)]:add(key+n,v)
                if not sem and arm!='Ridge':
                    add(key+'swap',infer(m,sp,y,'Reset' if arm=='Full' else 'Full'))
                if not sem and geo=='white':
                    add(key+'same_start',infer(m,transport,y,arm))
            if i%8==7:print(kind,i,flush=True)
        bundle={k:np.concatenate(x) for k,x in out.items()}
        for key,m in models.items():
            bundle[key+'phi']=m.phi.numpy()
            bundle[key+'table']=m.table.numpy()
        assert all(np.isfinite(x).all() for x in bundle.values())
        np.savez(d/(kind+'.npz'),**bundle)
    write(d/'timing.json',timing)
    seal(d)
if __name__=='__main__':
    with torch.no_grad():
        {'dev':dev,'lock':lock,'predict':predict}[sys.argv[1]](*sys.argv[2:])
