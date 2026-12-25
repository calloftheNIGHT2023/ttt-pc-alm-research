from nets import *
def bundle():
    d=R/'support';d.mkdir()
    r=data()
    with np.load(R/'input'/'fixed.npz') as f:rep={'X':f['X'],'b':f['b']}
    samples=[episode(r,rep,*draw,train=False) for draw in draws(r,1219411,test=True)]
    pack={k:np.concatenate([s[k] for s in samples]) for k in samples[0]}
    assert 'label' not in pack and np.all(np.repeat(groups()[2],8)==pack['usr'])
    np.savez(d/'context.npz',**pack)
    write(d/'status.json',dict(utc=now(),trained=verify(R/'train')))
    seal(d)
    return pack,rep
@torch.no_grad()
def predict():
    frozen()
    verify(R/'train')
    data,rep=bundle()
    d=R/'out';d.mkdir()
    geo=[]
    for i in range(0,len(data['usr']),24):
        x,y,w=inp({k:data[k][i:i+24] for k in ['x','y','w']})
        geo.append((geom(x,y),w))
    n=data['n']
    idx=np.repeat(np.arange(len(n)),n)
    q=data['q']
    fixed=rep['X'][q].astype('f')
    base=rep['b'][q].astype('f')
    meta={}
    for seed in S:
        cached=[]
        for a in ARMS:
            t0=time.perf_counter()
            m=load(a,seed)
            preds=[]
            stats=[]
            for i,(A,w) in enumerate(geo):
                if a in CORE:
                    p,path,stat=m(A,w,trace=True)
                    stats.append(stat.numpy())
                    if a=='PC':cached.append(path)
                elif a in ['Cut','Recalc']:
                    p=m(A,w,force='Local',path=cached[i] if a=='Cut' else None)
                else:p=m(A,w)
                preds.append(p.numpy())
            coeff=np.concatenate(preds,axis=1)
            out=np.stack([np.clip(base+v[idx,0]+np.einsum('ij,ij->i',v[idx,1:],fixed),1.,5.) for v in coeff])
            assert np.isfinite(out).all()
            np.savez(d/f'{a}_{seed}.npz',score=out,coeff=coeff)
            meta[f'{a}_{seed}']=dict(sec=time.perf_counter()-t0,stats=np.mean(stats,axis=0).tolist() if stats else None)
            print(a,seed,round(meta[f'{a}_{seed}']['sec'],3),flush=True)
    write(d/'meta.json',meta)
    write(d/'status.json',dict(utc=now(),support=verify(R/'support'),queries=len(q)))
    seal(d)
if __name__=='__main__':predict()
