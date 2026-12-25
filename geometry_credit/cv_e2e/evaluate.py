"""Lock validation before reading test. Save all test predictions before scoring."""
from train import (HERE,S,MODES,old,torch,np,sha,get,write,now,inputs,files,Solver,
                   Path,sys,time,traceback,unpack,loss)

def verify(d):
    assert get(d/'manifest.json')['sha']==files(d),d
def model(d,file):
    m=Solver()
    m.load_state_dict(torch.load(d/file,weights_only=True))
    return m.eval().double()
def risk(raw,Y,wt):
    den=Y.var(1).clamp_min(1e-8)
    e=(raw-Y.unsqueeze(-1))/den[:,None,None].sqrt()
    a=e.square().mean((1,2))
    u=e.mean(2).square().mean(1)
    c=(32*u-a)/31
    w=(e*wt[:,None]).sum(2).square().mean(1)
    return torch.stack([a,c,u,w,w-u],1)
def assesshash():
    return {p.name:sha(p) for p in [HERE/'evaluate.py',HERE/'audit.py']}
def validate(C,base,d):
    tr=base/'training'
    B=old.checked(old.paths(C),'basis')['basis']
    X=old.checked(old.paths(C),'train')[40000:]
    st=old.gen(1218111,128)
    batches=[unpack(X,B,128,st) for _ in range(12)]
    chosen={}
    per={}
    for seed in S:
        for k,mode in enumerate(MODES):
            opts={}
            for init in ['flat','pulse']:
                for j in (48,96,144,192):
                    fn=f'{seed}_{mode}_{init}_{j:03}.pt'
                    m=model(tr,fn)
                    terms=[]
                    for sp,y,Y in batches:
                        pred,diag=m(sp,y,1-k,trace=True)
                        val=risk(diag['raw'],Y,diag['weights'])
                        assert torch.allclose(val[:,3],loss(pred,Y))
                        terms.append(val)
                    vals=torch.cat(terms).numpy()
                    assert np.isfinite(vals).all()
                    per[fn]=vals
                    opts[fn]=vals.mean(0).tolist()
            win=min(opts,key=lambda x:opts[x][3])
            chosen[f'{seed}_{mode}']=dict(file=win,hash=sha(tr/win),scores=opts[win],all=opts)
            print(win,opts[win],flush=True)
    np.savez(d/'valid.npz',**per)
    write(d/'lock.json',dict(utc=now(),columns=['A','C','U32','W32','W32-U32'],chosen=chosen,
                             train_manifest=sha(tr/'manifest.json'),code=assesshash()))
def holdout(C,base,d):
    vd=base/'validation'
    tr=base/'training'
    verify(vd)
    lock=get(vd/'lock.json')
    assert lock['code']==assesshash() and lock['train_manifest']==sha(tr/'manifest.json')
    nets={}
    for name,info in lock['chosen'].items():
        assert sha(tr/info['file'])==info['hash']
        nets[name]=model(tr,info['file'])
    write(d/'open.json',dict(utc=now(),lock=sha(vd/'lock.json'),code=assesshash()))
    B=old.checked(old.paths(C),'basis')['basis']
    X=old.checked(old.paths(C),'test')
    data=[]
    # Labels are stored separately. None of the models receives them.
    for stream in (1218121,1218122):
        streams=old.gen(stream,128)
        data.extend([old.batch(X,B,128,streams) for _ in range(16)])
    K,Y,Q,W,T,ids=(torch.cat(i) for i in zip(*data))
    np.savez(d/'support.npz',K=K.numpy(),y=Y.numpy(),Q=Q.numpy(),W=W.numpy(),ids=ids.numpy())
    np.save(d/'answers.npy',T.numpy())
    del T,data
    start=time.perf_counter()
    specs=[old.k.spectral(*[v[i:i+8] for v in (K,Q,W)])[:4] for i in range(0,256,8)]
    walls={'spectral':time.perf_counter()-start}
    for name,m in nets.items():
        native=int(name.endswith('Full'))
        cache={}
        def add(key,val):
            cache.setdefault(key,[]).append(val.numpy().copy())
        walls[name]={'native':[],'replay':[]}
        for i,sp in enumerate(specs):
            y=Y[i*8:i*8+8]
            tic=time.perf_counter()
            pred,trace=m(sp,y,native,trace=True)
            walls[name]['native'].append(time.perf_counter()-tic)
            add('path',trace['path'].squeeze(2).transpose(0,1))
            add('pred',pred)
            tic=time.perf_counter()
            for hard in (0,1):
                pair=[]
                for keep in (0,1):
                    key=('H' if hard else 'S')+str(keep)
                    rep,diag=m(sp,y,keep,hard,replay=trace['path'],trace=True)
                    if not hard and keep==native:
                        assert torch.equal(rep,pred)
                    for field in ['raw','rss','weights']:
                        add(key+field,diag[field])
                    pair.append(diag)
                if hard: continue
                a,b=pair
                assert torch.equal(a['first'],b['first'])
                err=b['rhs']-a['rhs']
                u=b['second']
                coef=(err*u).sum(1)/u.square().sum(1).clamp_min(1e-24)
                proj=torch.minimum(coef,trace['path'][1,:,0])
                den=err.norm(dim=1).clamp_min(1e-24)
                add('transverse',(err-coef[:,None]*u).norm(dim=1)/den)
                add('bounded',(err-proj[:,None]*u).norm(dim=1)/den)
                add('magnitude',den)
            walls[name]['replay'].append(time.perf_counter()-tic)
        blobs={k:np.concatenate(v) for k,v in cache.items()}
        blobs.update(table=m.table.numpy(),phi=m.phi.numpy())
        assert all(np.isfinite(v).all() for v in blobs.values())
        np.savez(d/(name+'.npz'),**blobs)
        print(name,'forward seconds',sum(walls[name]['native']),flush=True)
    write(d/'time.json',walls)
if __name__=='__main__':
    C,base=map(Path,sys.argv[1:3])
    stage=sys.argv[3]
    tr=base/'training'
    verify(tr)
    assert get(tr/'freeze.json')['sha']==inputs(C)
    d=base/stage
    d.mkdir(exist_ok=False)
    try:
        with torch.no_grad():
            {'validation':validate,'prediction':holdout}[stage](C,base,d)
        write(d/'manifest.json',dict(utc=now(),sha=files(d)))
    except Exception:
        (d/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
