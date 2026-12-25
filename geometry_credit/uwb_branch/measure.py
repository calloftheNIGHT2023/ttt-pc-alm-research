from solver import *
@torch.inference_mode()
def run():
    lock()
    d=R/'timing';d.mkdir()
    a=dict(np.load(R/'input'/'train.npz'))
    args=inputs(a,np.load(R/'input'/f'{SEEDS[0]}.npy')[0])
    cases={}
    for j in LEARN+['LM']:
        m=trained(j,SEEDS[0])
        for k in K:cases[f'{j}_{k}']=lambda m=m,k=k:m(*args,Kmax=k,allsteps=False)
    cases['init']=lambda:start(*args[:2])
    rng=np.random.default_rng(1219621)
    times={j:[] for j in cases}
    for r in range(36):
        for j in rng.permutation(list(cases)):
            t=time.perf_counter_ns()
            val=cases[j]()
            dt=time.perf_counter_ns()-t
            if r>=5:times[j].append(dt/32000.)
    med={k:float(np.median(v)) for k,v in times.items()}
    print({k:round(v,2) for k,v in med.items() if k.endswith('_4') or k=='init'})
    write(d/'times.json',dict(utc=now(),train=verify(R/'train'),us=med,samples=times))
    seal(d)
if __name__=='__main__':run()
