from core_order import *
def timing(z,pars,modes,seed,warm,reps):
    rng=np.random.default_rng(seed);entries={};out=np.empty((len(z),3))
    for s,n,k in keys():
        name=key(s,n,k)
        for mode in ([modes[name]] if modes else [0,1]):
            tag=name if modes else name+'_'+str(mode)
            entries[tag]=(z,pars[s,n],base(n),k,mode,out)
    stats={nm:[] for nm in entries}
    for j in range(warm+reps):
        for nm in rng.permutation(list(entries)):
            v=e.call(*entries[nm])
            if j>=warm:stats[nm].append(v)
    return stats
def predict(a,pars,modes):
    z=native.packed(a)
    return {key(s,n,k):e.simulate(z,pars[s,n],base(n),k,modes[key(s,n,k)]) for s,n,k in keys()}
def rankings(dev,times):
    return {f'{s}_{f}':sorted([key(s,n,k) for n in ns for k in steps(n)],key=lambda a:(dev[a],np.median(times[a]),a))
            for s in SEEDS for f,ns in FAMS.items()}
def choose(plan,times):
    chosen=[]
    for tag,names in plan['rank'].items():
        s,f=tag.split('_')
        for B in BUD:
            feasible=[n for n in names if np.median(plan['us'][n])<=B]
            getfirst=lambda p:next((n for n in feasible if np.percentile(times[n],p)<=B),None)
            chosen.append(dict(seed=int(s),family=f,budget=B,dev=next(iter(feasible),None),median=getfirst(50),tail=getfirst(90)))
    return chosen
def noise_names(choices):
    tags=set(key(s,n,k) for s in SEEDS for n in ('SC','VC','CV','SV','SF') for k in (4,8))
    tags.update(r['median'] for r in choices if r['family'] in ('C','Free','GN','LM') and r['budget']==1 and r['median'])
    return sorted(tags)
def perturb(a,t,sign):
    y=a['Y'].copy();y[:,3:]+=np.array(sign)*t
    assert y.min()>0 and np.array_equal(y[:,:3],a['Y'][:,:3])
    return {**a,'Y':y}
SIGNS=[(1,1),(-1,-1),(1,-1),(-1,1)]
def noise_predict(a,pars,modes,tags):
    allp={}
    for t in [.04,.02]:
        for j,sign in enumerate(SIGNS):
            z=native.packed(perturb(a,t,sign))
            for name in tags:
                s,n,k=name.split('_')
                value=e.simulate(z,pars[int(s),n],base(n),int(k),modes[name])
                allp.setdefault(name,[]).append(value)
    return {k:np.stack(v) for k,v in allp.items()}
def run():
    guard();verify(R/'pre');h=verify(R/'train')
    a={k:v[:256] for k,v in np.load(R/'pre/train.npz').items()}
    net={(s,n):model(s,n) for s,n in models()}
    params={(s,n):e.par(m,base(n)) for (s,n),m in net.items()}
    checked={f'{s}_{n}':e.match(m,base(n),a) for (s,n),m in net.items()}
    for s in SEEDS:
        for c,v in [('SC','VC'),('CV','SV')]:
            assert np.array_equal(params[s,c],params[s,v])
        for n in ['Free','SF']:
            m=net[s,n];assert m.ctrl[:,5].abs().max()>0 and not torch.equal(m.ctrl[:,3],m.ctrl[:,4])
    print('native vs torch',np.max(list(checked.values())),flush=True)
    sel=timing(native.packed(a),params,None,1222321,5,21)
    modes={key(s,n,k):int(np.median(sel[key(s,n,k)+'_1'])<np.median(sel[key(s,n,k)+'_0'])) for s,n,k in keys()}
    ref=dict(np.load(R/'pre/anchors.npz'))
    dev=contexts(DEV,**ref)
    y=labels(DEV,dev)
    tm=timing(native.packed(dev),params,modes,1222322,3,15)
    results=predict(dev,params,modes)
    err={n:float(rmse(((v-y)**2).mean(1),dev)) for n,v in results.items()}
    plan=dict(train=h,script=sha(Path(__file__)),selection=sel,modes=modes,native=checked,dev_cm=err,us=tm,rank=rankings(err,tm),
              dev_windows=np.bincount(dev['route']).tolist(),utc=now())
    d=R/'plan';d.mkdir();write(d/'dev.json',plan);seal(d)
    print('locked dev',plan['dev_windows'],sum(modes.values()),len(modes),flush=True)
    a=contexts(TEST,**ref)
    assert 'label' not in a
    d=R/'inputs';d.mkdir()
    np.savez(d/'data.npz',**a)
    write(d/'config.json',dict(plan=verify(R/'plan'),routes=np.bincount(a['route']).tolist(),utc=now()))
    seal(d)
    print('test support counts',np.bincount(a['route']),flush=True)
    times=timing(native.packed(a),params,modes,1222323,3,31)
    choices=choose(plan,times);tags=noise_names(choices)
    d=R/'times';d.mkdir()
    write(d/'lock.json',dict(inputs=verify(R/'inputs'),us=times,choices=choices,probes=tags,utc=now()))
    seal(d)
    raw=predict(a,params,modes)
    for s in SEEDS:
        for c,v in [('SC','VC'),('CV','SV')]:
            assert abs(raw[key(s,c,1)]-raw[key(s,v,1)]).max()<1e-9
    noise=noise_predict(a,params,modes,tags)
    d=R/'pred';d.mkdir()
    np.savez(d/'raw.npz',**raw);np.savez(d/'noise.npz',**noise)
    write(d/'record.json',dict(times=verify(R/'times'),utc=now()))
    seal(d)
    print('locked before readout',len(raw),len(tags),verify(d))
if __name__=='__main__':run()
