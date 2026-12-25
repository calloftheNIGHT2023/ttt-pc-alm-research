from fit_vision import *
from queue_local import queue
SUB=ROOT/'semantic'
def frozen():return fitcode()|code(['semantic.py','SEMANTIC.md','queue_local.py'])
def check():
    SUB.mkdir(exist_ok=False)
    write(SUB/'freeze.json',dict(utc=now(),code=frozen(),training=sha(ROOT/'features'/'manifest.json')))
    F=features('train')
    bat=batch(F,streams(1218300),True)
    ids,w,y,T,b,group=bat
    assert torch.equal(group.gather(1,F['labels'][ids]),torch.cat([y,T],1).bool())
    assert group.sum(1).eq(5).all()
    report={}
    for geo in GEOS:
        sp,y,T=inputs(F,geo,bat)
        for arm in ARMS:
            m=Solver('pulse',steps=7).double()
            def obj():return loss(infer(m,sp,y,arm),T).mean()
            obj().backward()
            for name,p,i in [('inverse',m.phi,1),('ridge',m.table,(0,0)),('gain',m.phi,5)]:
                with torch.no_grad():
                    base=p[i].item()
                    ad=p.grad[i].item()
                    p[i]=base+1e-7
                    hi=obj().item()
                    p[i]=base-1e-7
                    lo=obj().item()
                    p[i]=base
                    fd=(hi-lo)/2e-7
                    assert abs(ad-fd)<1e-5,(ad,fd)
                    report[geo+'_'+arm+'_'+name]=[ad,fd]
    write(SUB/'checks.json',report)
    print('semantic checks passed')
def run(geo,arm):
    assert get(SUB/'freeze.json')['code']==frozen()
    assert (SUB/'checks.json').exists()
    d=SUB/(geo+'_'+arm)
    d.mkdir(exist_ok=False)
    F=features('train')
    write(d/'freeze.json',dict(utc=now(),code=frozen(),arm=arm,geo=geo))
    failures=[]
    for seed in SEEDS:
        for init in ['flat','pulse']:
            m=Solver(init)
            opt=torch.optim.Adam(m.parameters(),lr=.02)
            st=streams(seed)
            t=time.perf_counter()
            for j in range(1,193):
                bat=batch(F,st,True)
                digest=hashlib.sha256()
                for u in bat[:4]:digest.update(u.numpy().tobytes())
                sp,y,Y=inputs(F,geo,bat,True)
                start=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                p=infer(m,sp,y,arm)
                objective=loss(p,Y).mean()
                objective.backward()
                v=vec(m)
                norm=v.norm()
                if not torch.isfinite(norm) or not torch.isfinite(objective):
                    failures.append(dict(seed=seed,init=init,step=j,nmse=str(objective.item()),grad=str(norm.item())))
                    write(d/f'exception_{seed}_{init}.json',failures[-1])
                    break
                opt.step()
                row=dict(seed=seed,init=init,step=j,nmse=objective.item(),grad=norm.item(),seconds=time.perf_counter()-start,
                        input_hash=digest.hexdigest(),phi=v[-8:].tolist(),table=v[:-8].norm().item(),
                        acc=float(((p>=.5)==Y).float().mean()))
                with (d/'steps.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
                if j%48==0:
                    torch.save(m.state_dict(),d/f'{seed}_{init}_{j:03}.pt')
                    print(geo,arm,seed,init,j,round(time.perf_counter()-t,1),flush=True)
    write(d/'failures.json',failures)
    seal(d)
def dev(geo,arm):
    src=SUB/(geo+'_'+arm)
    verify(src)
    assert get(src/'freeze.json')['code']==frozen()
    d=SUB/('dev_'+geo+'_'+arm)
    d.mkdir(exist_ok=False)
    F=features('valid')
    st=streams(1218311)
    batches=[inputs(F,geo,batch(F,st,True)) for _ in range(12)]
    scores={};chosen={}
    for seed in SEEDS:
        options={}
        for init in ['flat','pulse']:
            for step in [48,96,144,192]:
                fn=f'{seed}_{init}_{step:03}.pt'
                if not (src/fn).exists():
                    assert get(src/'failures.json')
                    continue
                m=checkpoint(src/fn)
                vals=torch.cat([loss(infer(m,sp,y,arm),Y) for sp,y,Y in batches]).numpy()
                assert np.isfinite(vals).all()
                scores[fn]=vals
                options[fn]=vals.mean().item()
        winner=min(options,key=options.get)
        chosen[f'{geo}_{arm}_{seed}']=dict(fn=winner,sha=sha(src/winner),all=options)
        print(geo,arm,winner,options[winner])
    np.savez(d/'tasks.npz',**scores)
    write(d/'chosen.json',chosen)
    seal(d)
def lock():
    d=SUB/'validation'
    winners={};hashes={}
    for geo in GEOS:
        for arm in ARMS:
            name=geo+'_'+arm
            for k in [name,'dev_'+name]:
                verify(SUB/k)
                hashes[k]=sha(SUB/k/'manifest.json')
            winners.update(get(SUB/('dev_'+name)/'chosen.json'))
    assert len(winners)==12
    d.mkdir(exist_ok=False)
    write(d/'lock.json',dict(utc=now(),sha=frozen()|code(['audit_semantic.py']),sources=hashes,models=winners))
    seal(d)
def predict(geo):
    verify(SUB/'validation')
    ck=get(SUB/'validation'/'lock.json')
    assert ck['sha']==frozen()|code(['audit_semantic.py'])
    src=ROOT/('pred_'+geo)
    verify(src)
    d=SUB/('pred_'+geo)
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),lock=sha(SUB/'validation'/'lock.json'),base=sha(src/'manifest.json')))
    cache={}
    with np.load(src/'binary.npz') as f:
        K,Q,W,y=[torch.from_numpy(f[k]) for k in ['K','Q','W','y']]
    # Predictor has no test labels, class masks or image IDs.
    specs=[old.k.spectral(K[i:i+8],Q[i:i+8],W[i:i+8])[:4] for i in range(0,256,8)]
    timing={}
    for key,v in ck['models'].items():
        if not key.startswith(geo+'_'):continue
        path=SUB/key.rsplit('_',1)[0]/v['fn']
        assert sha(path)==v['sha']
        m=checkpoint(path)
        arm=key.split('_')[1]
        t=time.perf_counter()
        vals=[infer(m,sp,y[j*8:j*8+8],arm,True) for j,sp in enumerate(specs)]
        timing[key]=(time.perf_counter()-t)/256*1000
        for n,tensors in zip(['pred','chains','rss','wt'],zip(*vals)):cache[key+n]=torch.cat(tensors).numpy()
        cache[key+'phi']=m.phi.numpy()
        cache[key+'table']=m.table.numpy()
        print(key,timing[key],flush=True)
    np.savez(d/'outputs.npz',**cache)
    write(d/'timing.json',timing)
    seal(d)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='check':check()
    elif cmd=='run':run(*sys.argv[2:])
    elif cmd=='batch':
        kind=sys.argv[2]
        if kind=='predict':queue([('semantic/pred_'+g,'semantic.py',[kind,g]) for g in GEOS],2)
        else:queue([('semantic/'+('dev_' if kind=='dev' else '')+g+'_'+a,'semantic.py',[kind,g,a]) for a in ARMS for g in GEOS],6)
    else:
        with torch.no_grad():{'dev':dev,'lock':lock,'predict':predict}[cmd](*sys.argv[2:])
