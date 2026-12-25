from spectral import *
def bench(z,ps,select,seed,warm,reps):
    rng=np.random.default_rng(seed)
    cases={};out=np.empty((len(z),3))
    for s,n,k in keys():
        name=key(s,n,k)
        for mode in ([0,1] if select is None else [select[name]]):
            cases[name+('_'+str(mode) if select is None else '')]=(z,ps[s,n],n,k,mode,out)
    times={nm:[] for nm in cases}
    for i in range(warm+reps):
        for nm in rng.permutation(list(cases)):
            dt=call(*cases[nm])
            if i>=warm:times[nm].append(dt)
    return times
def predictions(z,ps,sel):
    return {key(s,n,k):simulate(z,ps[s,n],n,k,sel[key(s,n,k)]) for s,n,k in keys()}
def choose(dev,rt):
    choices={}
    for s in SEEDS:
        for fam,members in FAMS.items():
            names=[key(s,n,k) for n in members for k in steps(n)]
            t=lambda a:float(np.median(rt[a]))
            prec={str(cm):min((nm for nm in names if dev[nm]<=cm),key=t,default=None) for cm in TARGET}
            lim={str(b):min((nm for nm in names if t(nm)<=b),key=lambda a:dev[a],default=None) for b in BUDGET}
            choices[f'{s}_{fam}']=dict(target=prec,budget=lim)
    return choices
def run():
    guard();verify(R/'train')
    a={k:v[:256] for k,v in original().items()}
    ms={(s,n):getmodel(n,s) for s in SEEDS for n in TYPES}
    ps={k:par(m,k[1]) for k,m in ms.items()}
    report={f'{s}_{n}':match(m,n,a) for (s,n),m in ms.items()}
    selection=bench(native.packed(a),ps,None,1221911,5,21)
    modes={key(s,n,k):int(np.median(selection[key(s,n,k)+'_1'])<np.median(selection[key(s,n,k)+'_0'])) for s,n,k in keys()}
    print('selected SIMD',sum(modes.values()),'of',len(modes),'max error',np.max(list(report.values())),flush=True)
    dev,y=devset();z=native.packed(dev)
    timing=bench(z,ps,modes,1221912,3,11)
    pred=predictions(z,ps,modes)
    scores={nm:float(100*np.sqrt(np.mean([np.mean((p[dev['route']==j]-y[dev['route']==j])**2) for j in range(6)]))) for nm,p in pred.items()}
    policies=choose(scores,timing)
    d=R/'plan';d.mkdir()
    write(d/'plan.json',dict(train=verify(R/'train'),utc=now(),modes=modes,errors=report,selection=selection,devtime=timing,
          devcm=scores,choices=policies))
    write(d/'spectral_dev.json',theory(timing))
    seal(d)
    for s in SEEDS:
        print('locked',s,[(f,policies[f'{s}_{f}']['target']['30'],policies[f'{s}_{f}']['budget']['1.0']) for f in PRIMARY],flush=True)
    data=devices()
    assert 'label' not in data
    d=R/'inputs';d.mkdir()
    np.savez(d/'data.npz',**data)
    write(d/'setup.json',dict(plan=verify(R/'plan'),utc=now(),groups=np.bincount(data['group']).tolist(),routes=np.bincount(data['route']).tolist()))
    seal(d)
    print('device 2',get(d/'setup.json'),flush=True)
    z=native.packed(data)
    tm=bench(z,ps,modes,1221913,3,31)
    p=predictions(z,ps,modes)
    d=R/'pred';d.mkdir()
    np.savez(d/'predictions.npz',**p)
    write(d/'times.json',dict(inputs=verify(R/'inputs'),utc=now(),us=tm))
    write(d/'spectral.json',theory(tm))
    seal(d)
    print('sealed',verify(d),flush=True)
if __name__=='__main__':run()
