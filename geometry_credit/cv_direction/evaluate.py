from data import *
def code():
    return frozen()|{k:sha(HERE/k) for k in ['evaluate.py','FIXED_POINT.md','fixed.py','score_signed.py','queue_signed.py']}
def dev(geo,arm):
    src=ROOT/(geo+'_'+arm)
    verify(src)
    assert get(src/'freeze.json')['code']==frozen()
    d=ROOT/('valid_'+geo+'_'+arm)
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha=code(),train=sha(src/'manifest.json')))
    F=features('valid')
    g=streams(1218411)
    data=[spec(F,geo,task(F,g)) for _ in range(12)]
    scores={};wins={}
    for seed in SEEDS:
        choices={}
        for init in ['flat','pulse']:
            for j in [48,96,144,192]:
                name=f'{seed}_{init}_{j:03}.pt'
                if not (src/name).exists():
                    assert get(src/'failures.json')
                    continue
                m=ck(src/name)
                pred=torch.cat([m(sp,y,arm) for sp,y,Y in data])
                target=torch.cat([Y for sp,y,Y in data])
                values=torch.stack([acc(pred,target),torch.nn.functional.softplus(-pred*target).mean(1)],1).numpy()
                assert np.isfinite(values).all()
                scores[name]=values
                choices[name]=values.mean(0).tolist()
        best=min(choices,key=lambda k:(-choices[k][0],choices[k][1]))
        wins[f'{geo}_{arm}_{seed}']=dict(file=best,hash=sha(src/best),all=choices)
        print(geo,arm,best,choices[best],flush=True)
    np.savez(d/'scores.npz',**scores)
    write(d/'choices.json',wins)
    seal(d)
def ridge(sp,y):
    K,Q,w,L=sp
    n=K.shape[1]
    mean=y.mean(1,keepdim=True)
    ky=K.mT@(y-mean).unsqueeze(-1)
    coeffs=[('abs1',torch.ones_like(L[0:1]))]+[(str(i),L.mean(1,keepdim=True)*(10**(i/2))) for i in range(-8,9)]
    intercepts=[1.,.5,1.5,0.,2.,-.5]
    preds=[];names=[];errs=[];standard=[]
    for tag,lam in coeffs:
        w1=ky/(L+lam)
        f=Q@w1
        hat=(K.square()/(L+lam).mT).sum(-1)+1/n
        resid=((K@w1).squeeze(-1)+mean-y)/(1-hat).clamp_min(1e-12)
        errs.append(resid.square().mean(1))
        standard.append(f.squeeze(2)+mean)
        for mult in intercepts:
            preds.append(f.squeeze(2)+mult*mean)
            names.append(tag+'_'+str(mult))
    idx=torch.stack(errs,1).argmin(1)
    loo=torch.stack(standard,1)[torch.arange(len(idx)),idx]
    return names,torch.stack(preds,1),loo
def lock():
    d=ROOT/'lock'
    picks={};sources={};closed={};allval={}
    F=features('valid')
    verify(BACK/'semantic'/'validation')
    previous=get(BACK/'semantic'/'validation'/'lock.json')
    for geo in GEOS:
        for arm in ARMS:
            key=geo+'_'+arm
            tr=ROOT/key
            s=ROOT/('valid_'+key)
            verify(s);verify(tr)
            rec=get(s/'freeze.json')
            assert rec['sha']==code() and rec['train']==sha(tr/'manifest.json')
            sources[key]=sha(s/'manifest.json')
            picks.update(get(s/'choices.json'))
        g=streams(1218411)
        scores=[]
        for _ in range(12):
            sp,y,Y=spec(F,geo,task(F,g))
            tags,z,loo=ridge(sp,y)
            scores.append(((z>=0)==(Y[:,None]>0)).double().mean(2))
        arr=torch.cat(scores).numpy()
        val=arr.mean(0)
        def key(i):
            t,m=tags[i].split('_')
            return (-val[i],abs(float(m)-1),-100 if i<6 else int(t))
        winner=min(range(len(tags)),key=key)
        closed[geo]=dict(index=winner,choice=tags[winner],choices=dict(zip(tags,val.tolist())))
        allval[geo]=arr
        print('closed',geo,tags[winner],val[winner])
    assert len(picks)==16
    d.mkdir(exist_ok=False)
    np.savez(d/'closed.npz',**allval)
    write(d/'lock.json',dict(utc=now(),code=code(),picks=picks,sources=sources,closed=closed,
        prior={k:v for k,v in previous['models'].items() if '_Full_' in k}))
    seal(d)
def test(geo):
    from fixed import fixed,converged
    verify(ROOT/'lock')
    rec=get(ROOT/'lock'/'lock.json')
    assert rec['code']==code()
    models={}
    for key,item in rec['picks'].items():
        if not key.startswith(geo+'_'):continue
        pt=ROOT/key.rsplit('_',1)[0]/item['file']
        assert sha(pt)==item['hash']
        models[key]=ck(pt)
    earlier={}
    for key,item in rec['prior'].items():
        if not key.startswith(geo+'_'):continue
        path=BACK/'semantic'/key.rsplit('_',1)[0]/item['fn']
        assert sha(path)==item['sha']
        earlier[key]=legacy.checkpoint(path)
    d=ROOT/('test_'+geo)
    d.mkdir(exist_ok=False)
    write(d/'open.json',dict(utc=now(),lock=sha(ROOT/'lock'/'lock.json')))
    F=features('test')
    data=[]
    for stream in [1218421,1218422]:
        g=streams(stream)
        data.extend(task(F,g) for j in range(16))
    np.save(d/'answers.npy',torch.cat([a[3] for a in data]).numpy())
    data=[a[:3] for a in data]
    store={};times={}
    def put(k,v):store.setdefault(k,[]).append(v.numpy().copy())
    def clock(k,t):times.setdefault(k,[]).append(time.perf_counter()-t)
    for j,(ids,w,y) in enumerate(data):
        X=F[geo][ids]
        xc=X-X[:,:128].mean(1,keepdim=True)
        K,Q=xc[:,:128],xc[:,128:]
        t=time.perf_counter()
        sp=old.k.spectral(K,Q,w)[:4]
        clock('shared',t)
        for k,v in [('K',K),('Q',Q),('y',y),('W',w),('ids',ids)]:put(k,v)
        raw_sp=old.k.spectral(X[:,:128],X[:,128:],w)[:4]
        for name,model in earlier.items():
            put('old'+name,2*legacy.infer(model,raw_sp,(y+1)/2,'Full')-1)
        t=time.perf_counter()
        tags,grid,loo=ridge(sp,y)
        clock('grid',t)
        idx=rec['closed'][geo]['index']
        put('closed',grid[:,idx]);put('ridge1',grid[:,0]);put('loo',loo)
        t=time.perf_counter()
        lam,coef=tags[idx].split('_')
        lam=1. if idx<6 else sp[3].mean(1,keepdim=True)*10**(int(lam)/2)
        mean=y.mean(1,keepdim=True)
        one=(sp[1]@((sp[0].mT@(y-mean).unsqueeze(2))/(sp[3]+lam))).squeeze(2)+float(coef)*mean
        clock('one',t)
        assert torch.allclose(one,grid[:,idx])
        names=list(models)
        for key in names[j%len(names):]+names[:j%len(names)]:
            arm=key.split('_')[1]
            m=models[key]
            t=time.perf_counter()
            pred,rec0=m(sp,y,arm,trace=True)
            clock(key,t)
            put(key,pred)
            for field in ['chain','rss','weights']:put(key+'_'+field,rec0[field])
            put(key+'_delta',(rec0['w']-rec0['before']).norm(dim=1))
            if arm in ('Full','Reset'):
                other='Reset' if arm=='Full' else 'Full'
                put(key+'_swap',m(sp,y,other))
                swapped,rec1=m(sp,y,other,path=rec0['path'],trace=True)
                assert torch.equal(rec0['w1'],rec1['w1'])
                put(key+'_path',swapped)
                e=rec0['rhs2']-rec1['rhs2']
                a=rec0['w2']-rec0['w1']
                proj=(e*a).sum(1,keepdim=True)/a.square().sum(1,keepdim=True).clamp_min(1.e-28)
                put(key+'_gap',(e-proj*a).norm(dim=1)/e.norm(dim=1).clamp_min(1e-14))
            if arm=='Full':
                t=time.perf_counter()
                put(key+'_fixed',fixed(m,sp,y))
                clock(key+'_fixed',t)
                exact,checks=converged(m,K,Q,y)
                put(key+'_exact',exact)
                put(key+'_check',checks)
        if j%8==7:print(geo,j+1,flush=True)
    out={k:np.concatenate(v) for k,v in store.items()}
    for key,m in models.items():out[key+'_phi']=m.phi.numpy();out[key+'_table']=m.table.numpy()
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(d/'pred.npz',**out)
    write(d/'timing.json',times)
    seal(d)
if __name__=='__main__':
    with torch.no_grad():{'dev':dev,'lock':lock,'test':test}[sys.argv[1]](*sys.argv[2:])
