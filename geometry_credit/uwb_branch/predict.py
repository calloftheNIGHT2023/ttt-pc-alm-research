from solver import *
@torch.no_grad()
def predict():
    a=testing()
    d=R/'pred';d.mkdir()
    n=len(a['A'])
    for seed in SEEDS:
        saved=[]
        for j in ARMS:
            m=trained(j,seed)
            vals=[];pts=[]
            for i in range(0,n,128):
                args=inputs(a,slice(i,i+128))
                if j=='PC':
                    (pred,loc),seq,_,_=m(*args,trace=True)
                    saved.append(seq)
                elif j in ['Cut','Zero']:
                    pred,loc=m(*args,path=saved[i//128],force='Cut' if j=='Cut' else 'Local')
                elif j=='Copy':pred,loc=m(*args,force='Vector')
                else:pred,loc=m(*args)
                vals.append(pred.numpy());pts.append(loc.numpy())
            p=np.concatenate(vals,axis=1);w=np.concatenate(pts,axis=1)
            assert np.isfinite(p).all() and np.isfinite(w).all()
            np.savez(d/f'{j}_{seed}.npz',p=p,w=w)
            if j=='PC':ref=p
            if j in ['Cut','Zero']:assert np.array_equal(p[0],ref[0])
            if j=='Copy':print('copy',seed,abs(p-ref).max(),flush=True)
    write(d/'status.json',dict(utc=now(),n=n,contexts=verify(R/'contexts')))
    seal(d)
if __name__=='__main__':predict()
