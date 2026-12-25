from unc import *
def bench(z,params,modes,seed,warm,k0):
    rng=np.random.default_rng(seed);entries={};out=np.empty((len(z),3))
    for s,n,k in keys():
        nm=key(s,n,k)
        for mode in ([modes[nm]] if modes else ([1] if n in CUSTOM else [0,1])):
            tag=nm if modes else nm+'_'+str(mode)
            entries[tag]=(z,params[s,n],n,k,mode,out)
    stats={nm:[] for nm in entries}
    for j in range(warm+k0):
        for nm in rng.permutation(list(entries)):
            t=call(*entries[nm])
            if j>=warm:stats[nm].append(t)
    return stats
def predict(a,params,modes):
    z=native.packed(a)
    return {key(s,n,k):simulate(z,params[s,n],n,k,modes[key(s,n,k)]) for s,n,k in keys()}
def rankdev(scores,times):
    return {f'{s}_{f}':sorted([key(s,n,k) for n in names for k in steps(n)],key=lambda j:(scores[j],np.median(times[j]),j))
               for s in SEEDS for f,names in FAMS.items()}
def choices(plan,times):
    rows=[]
    for tag,order in plan['rank'].items():
        s,f=tag.split('_')
        for B in BUD:
            ls=[j for j in order if np.median(plan['us'][j])<=B]
            choose=lambda b:next((j for j in ls if np.percentile(times[j],b)<=B),None)
            rows.append(dict(seed=int(s),family=f,budget=B,dev=next(iter(ls),None),median=choose(50),tail=choose(90)))
    return rows
INTER=['original','clear','last','flat','flatclear','noWrite','noKeep','off']
@torch.no_grad()
def controls(a,m,s,P):
    vals={};tr=[]
    for i in range(0,len(a['A']),192):
        args=inputs(a,slice(i,i+192))
        for name in INTER:
            if name=='original':
                z,T=m(*args,trace=True);tr.append(T.numpy());first=z[0]
            else:z=m(*args,cut=name)
            if name in ['clear','last','noKeep']:assert (z[0]-first).abs().max()<1.e-10
            vals.setdefault(name,[]).append(z[-1].numpy())
    out={str(s)+'_'+nm:np.concatenate(v) for nm,v in vals.items()}
    assert abs(out[str(s)+'_original']-P[key(s,'U',8)]).max()<1e-8
    out[str(s)+'_trace']=np.concatenate(tr,axis=1)
    return out
def run():
    guard()
    for sub in ['pre','train','build']:verify(R/sub)
    assert get(R/'pre/checks.json')['build']==verify(R/'build')
    m={(s,n):net(s,n) for s in SEEDS for n in ARMS}
    params={i:param(v,i[1]) for i,v in m.items()}
    a={k:v[:256] for k,v in np.load(R/'pre/train.npz').items()}
    comp={f'{s}_{n}':match(m[s,n],n,a) for s,n in m}
    print('replay max',np.max(list(comp.values())),flush=True)
    raw=bench(native.packed(a),params,None,1222713,5,21)
    modes={key(s,n,k):int(n in CUSTOM or np.median(raw[key(s,n,k)+'_1'])<np.median(raw[key(s,n,k)+'_0'])) for s,n,k in keys()}
    ref=dict(np.load(R/'pre/anchors.npz'))
    dev=contexts(DEV,**ref);y=labels(DEV,dev)
    tm=bench(native.packed(dev),params,modes,1222714,3,11)
    pred=predict(dev,params,modes)
    cm={nm:float(o.rmse(((z-y)**2).mean(1),dev)) for nm,z in pred.items()}
    plan=dict(train=verify(R/'train'),script=sha(Path(__file__)),native=comp,selection=raw,modes=modes,
              dev_cm=cm,us=tm,rank=rankdev(cm,tm),utc=now())
    d=R/'plan';d.mkdir();write(d/'dev.json',plan);seal(d)
    print('dev locked',len(cm),sum(modes.values()),flush=True)
    a=contexts(TEST,**ref)
    d=R/'inputs';d.mkdir()
    np.savez(d/'data.npz',**a)
    write(d/'config.json',dict(plan=verify(R/'plan'),routes=np.bincount(a['route']).tolist(),utc=now()));seal(d)
    print('support',np.bincount(a['route']),flush=True)
    times=bench(native.packed(a),params,modes,1222715,3,31)
    selected=choices(plan,times)
    d=R/'times';d.mkdir();write(d/'lock.json',dict(inputs=verify(R/'inputs'),us=times,choices=selected,utc=now()));seal(d)
    print('times locked',len(times),flush=True)
    p=predict(a,params,modes);counter={}
    for s in SEEDS:
        counter.update(controls(a,m[s,'U'],s,p))
    d=R/'pred';d.mkdir()
    np.savez(d/'raw.npz',**p);np.savez(d/'intervene.npz',**counter)
    write(d/'config.json',dict(times=verify(R/'times'),utc=now()));seal(d)
    print('sealed',verify(d),flush=True)
if __name__=='__main__':run()
