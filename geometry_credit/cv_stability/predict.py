from common import *
from validate import source
from gate import unroll
from anchored import anchored
def predict(C,root):
    vd=root/'validation'
    tr=root/'train'
    verify(vd)
    verify(tr)
    hist=prior(C)
    lock=get(vd/'lock.json')
    assert lock['sha']==source() and sha(tr/'manifest.json')==lock['train'] and sha(hist/'manifest.json')==lock['old']
    models={}
    for key,v in lock['models'].items():
        path=(hist if '_native_' in key else (root/('anchor'+key[:7]) if '_anchor_' in key else tr))/v['file']
        assert sha(path)==v['sha']
        models[key]=checkpoint(path)
    d=root/'prediction'
    d.mkdir(exist_ok=False)
    write(d/'open.json',dict(utc=now(),lock=sha(vd/'lock.json')))
    B=old.checked(old.paths(C),'basis')['basis']
    X=old.checked(old.paths(C),'test')
    raw=[]
    for seed in (1218221,1218222):
        st=old.gen(seed,128)
        raw.extend([old.batch(X,B,128,st) for _ in range(16)])
    K,y,Q,W,Y,ids=(torch.cat(items) for items in zip(*raw))
    np.savez(d/'inputs.npz',K=K.numpy(),y=y.numpy(),Q=Q.numpy(),W=W.numpy(),ids=ids.numpy())
    np.save(d/'answers.npy',Y.numpy())
    del Y,raw
    start=time.perf_counter()
    specs=[old.k.spectral(*[x[i:i+8] for x in (K,Q,W)])[:4] for i in range(0,256,8)]
    wall={'spectral':time.perf_counter()-start}
    cache={name:[] for name in models}
    names=list(models)
    for i,sp in enumerate(specs):
        for key in names[i%len(names):]+names[:i%len(names)]:
            t0=time.perf_counter()
            if '_anchor_' in key:result=anchored(models[key],sp,y[i*8:i*8+8],int(key.endswith('Full')),True)
            else:result=unroll(models[key],sp,y[i*8:i*8+8],int(key.endswith('Full')),'native' if '_native_' in key else 'r2',True)
            wall.setdefault(key,[]).append(time.perf_counter()-t0)
            cache[key].append(result)
        if i%8==7:print('tasks',8*(i+1),flush=True)
    for name,m in models.items():
        values={k:torch.cat(v).numpy() for k,v in zip(['pred','raw','rss','weights'],zip(*cache[name]))}
        assert all(np.isfinite(t).all() for t in values.values())
        np.savez(d/(name+'.npz'),**values,phi=m.phi.numpy(),table=m.table.numpy())
    write(d/'seconds.json',wall)
    seal(d)
if __name__=='__main__':
    with torch.no_grad():predict(*map(Path,sys.argv[1:]))
