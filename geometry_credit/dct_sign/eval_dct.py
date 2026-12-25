from solver_dct import *
def src():
    return source()|{n:sha(HERE/n) for n in ['eval_dct.py','run_dct.py','SCORE.md','audit_dct.py']}
@torch.no_grad()
def dev(arm):
    d=ROOT/arm
    verify(d);verify(ROOT/'data')
    assert get(d/'freeze.json')['src']==source()
    out=ROOT/('valid_'+arm)
    out.mkdir(exist_ok=False)
    write(out/'freeze.json',dict(utc=now(),sha=src(),base=sha(d/'manifest.json')))
    x=loadset(ROOT/'data'/'1218711.npz')
    arr=[fullsample(x,slice(i,i+64)) for i in range(0,len(x['Y']),64)]
    y=torch.cat([b for _,b in arr])
    valid={}
    saved={}
    for seed in SEEDS:
        scores={}
        for init in inits(arm):
            for j in [24,48,72,96]:
                name=f'{seed}_{init}_{j:03}.pt'
                m=restore(d/name)
                p=torch.cat([m(sp,arm) for sp,_ in arr])
                assert torch.isfinite(p).all()
                scores[name]=bitloss(p,y).item()
                saved[name]=p.numpy()
        best=min(scores,key=scores.get)
        valid[f'{arm}_{seed}']=dict(name=best,sha=sha(d/best),scores=scores)
        print(arm,best,scores[best],flush=True)
    write(out/'selected.json',valid)
    np.savez(out/'pred.npz',**saved)
    seal(out)
def lock():
    models={};parents={}
    for a in ARMS:
        d=ROOT/a;v=ROOT/('valid_'+a)
        parents[a]=verify(d);parents[v.name]=verify(v)
        assert get(v/'freeze.json')['sha']==src()
        assert get(v/'freeze.json')['base']==parents[a]
        models.update(get(v/'selected.json'))
    out=ROOT/'lock'
    out.mkdir(exist_ok=False)
    write(out/'selection.json',dict(utc=now(),src=source(),sha=src(),models=models,parents=parents))
    seal(out)
@torch.no_grad()
def test(arm):
    verify(ROOT/'lock');verify(ROOT/'queries');verify(ROOT/arm)
    rec=get(ROOT/'lock'/'selection.json')
    assert rec['sha']==src()
    out=ROOT/('test_'+arm)
    out.mkdir(exist_ok=False)
    write(out/'freeze.json',dict(utc=now(),lock=sha(ROOT/'lock'/'selection.json'),input=sha(ROOT/'queries'/'manifest.json')))
    x=loadset(ROOT/'queries'/'input.npz')
    result={};times={}
    def put(n,v):result.setdefault(n,[]).append(v.numpy())
    params={}
    for seed in SEEDS:
        k=f'{arm}_{seed}'
        selected=rec['models'][k]
        path=ROOT/arm/selected['name']
        assert sha(path)==selected['sha']
        m=restore(path)
        params[k]={n:p.numpy().tolist() for n,p in m.named_parameters()}
        for i in range(0,len(x['ids']),64):
            ix=slice(i,i+64)
            sp=spec(x,ix)
            tick=time.perf_counter()
            p=m(sp,arm)
            times.setdefault(k,[]).append(time.perf_counter()-tick)
            put(k,p)
            put(k+'_top',m(spec(x,ix,top=True),arm))
            put(k+'_flat',m(sp,arm,noext=True))
            if arm in ['Full','Reset']:
                other='Reset' if arm=='Full' else 'Full'
                ref,h=m(sp,arm,trace=True)
                torch.testing.assert_close(ref,p)
                put(k+'_swap',m(sp,other))
                put(k+'_path',m(sp,other,path=h['path']))
                if arm=='Full':
                    put(k+'_shuffle',m(sp,arm,path=h['path'],perm=True))
                    put(k+'_ess',1/h['weights'].square().sum(1))
                    put(k+'_sd',h['chain'].std(2))
            if i==0:print(k,'started',flush=True)
    store={k:np.concatenate(v) for k,v in result.items()}
    assert all(np.isfinite(v).all() for v in store.values())
    np.savez(out/'pred.npz',**store)
    write(out/'params.json',params)
    write(out/'timing.json',times)
    seal(out)
if __name__=='__main__':{'dev':dev,'lock':lock,'test':test}[sys.argv[1]](*sys.argv[2:])
