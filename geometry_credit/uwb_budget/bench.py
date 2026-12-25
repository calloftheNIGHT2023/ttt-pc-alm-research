from native import *
import platform
@torch.no_grad()
def benchmark():
    freeze();verify(R/'train')
    a={k:z[:256] for k,z in original().items()};z=packed(a)
    cases={};gaps={}
    for s in SEEDS:
        for n in METHODS:
            m=model(n,s);p=params(m,n)
            diff=abs(predict_native(n,z,p)-output(m,inputs(a)).numpy()).max()
            assert diff<1.e-8,(n,s,diff)
            gaps[f'{n}_{s}']=float(diff)
            for j,k in enumerate(K):
                cases[f'{n}_{s}_{k}']=(n,z,p,j,np.empty((len(z),3)))
    rng=np.random.default_rng(1221021)
    rec={k:[] for k in cases}
    for it in range(46):
        for key in rng.permutation(list(cases)):
            dt=call(*cases[key])
            if it>=5:rec[key].append(dt)
    quantiles={k:np.percentile(v,[10,50,90]).tolist() for k,v in rec.items()}
    for n in METHODS:print(n,[round(quantiles[f'{n}_{s}_4'][1],4) for s in SEEDS])
    d=R/'bench';d.mkdir()
    write(d/'bench.json',dict(utc=now(),train=verify(R/'train'),cpu=platform.processor(),torch=str(torch.__version__),gcc='MSYS2 GCC 15.2.0',
              raw=rec,us=quantiles,gaps=gaps))
    seal(d)
if __name__=='__main__':benchmark()
