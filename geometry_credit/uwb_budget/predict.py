from native import *
if __name__=='__main__':
    freeze();verify(R/'train');verify(R/'bench')
    a=contexts()
    d=R/'support';d.mkdir()
    np.savez(d/'support.npz',**a)
    write(d/'meta.json',dict(utc=now(),bench=verify(R/'bench'),counts=np.bincount(a['route']).tolist()))
    seal(d)
    print(len(a['A']),np.bincount(a['route']))
    z=packed(a)
    d=R/'pred';d.mkdir()
    for s in SEEDS:
        for n in METHODS:
            p=predict_native(n,z,params(model(n,s),n))
            if n=='PC':pc=p
            if n in ['Transfer','Drop']:assert np.array_equal(p[0],pc[0])
            if n=='Vector':assert abs(pc-p).max()<1e-7
            np.save(d/f'{n}_{s}.npy',p)
    write(d/'meta.json',dict(utc=now(),support=verify(R/'support')))
    seal(d)
