from base import *
def run(geo):
    src=ROOT/'semantic'
    verify(src/'validation')
    verify(src/'audit')
    d=ROOT/('cross_'+geo)
    d.mkdir(exist_ok=False)
    verify(ROOT/('pred_'+geo))
    write(d/'freeze.json',dict(utc=now(),sha=code(['CROSS.md','cross.py','audit_cross.py']),lock=sha(src/'validation'/'lock.json')))
    with np.load(ROOT/('pred_'+geo)/'binary.npz') as f:
        K,Q,y,w=[torch.from_numpy(f[k]) for k in ['K','Q','y','W']]
    networks={}
    for key,info in get(src/'validation'/'lock.json')['models'].items():
        if not key.startswith(geo+'_'):continue
        path=src/key.rsplit('_',1)[0]/info['fn']
        assert sha(path)==info['sha']
        networks[key]=checkpoint(path)
    out={}
    for j in range(0,256,8):
        sp=old.k.spectral(K[j:j+8],Q[j:j+8],w[j:j+8])[:4]
        for key,m in networks.items():
            for history in [0,1]:
                for center in [0,1]:
                    val=anchored(m,sp,y[j:j+8],history,anchor=bool(center))
                    out.setdefault(key+str(history)+str(center),[]).append(val.numpy())
        if j%64==56:print(geo,j+8,flush=True)
    np.savez(d/'pred.npz',**{k:np.concatenate(v) for k,v in out.items()})
    seal(d)
if __name__=='__main__':
    if sys.argv[1]=='batch':
        from queue_local import queue
        queue([('cross_'+x,'cross.py',[x]) for x in GEOS],2)
    else:
        with torch.no_grad():run(sys.argv[1])
