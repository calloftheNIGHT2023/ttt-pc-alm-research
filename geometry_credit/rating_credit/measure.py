from nets import *
import platform
@torch.inference_mode()
def bench():
    frozen();verify(R/'train')
    a=first()
    x,y,w=inp(a)
    z=ten(a['z']);base=ten(a['base'])
    cases={}
    for key in ARMS[:-2]:
        m=load(key,S[0])
        for k in K:
            def run(m=m,k=k,key=key):
                g=geom(x,y,spec(key))
                return apply(m(g,w,Kmax=k,allsteps=False),z,base)
            cases[f'{key}:{k}']=run
    cases['G_and_eigh']=lambda:geom(x,y,True)
    cases['G_only']=lambda:geom(x,y,False)
    cases['bias_only_native']=lambda:(base+y.sum(1,keepdim=True)/17).clamp(1.,5.)
    cases['ALS_native']=lambda:apply(torch.cat((torch.zeros(24,1),torch.linalg.solve(x.mT@x+torch.diag(lam),(y[:,None]@x).mT).squeeze(-1)),1),z,base)
    lam=load('ALS',S[0]).alslam
    rng=np.random.default_rng(1219421)
    raw={k:[] for k in cases}
    for i in range(36):
        for name in rng.permutation(list(cases)):
            t=time.perf_counter_ns()
            ans=cases[name]()
            dt=time.perf_counter_ns()-t
            if i>=5:raw[name].append(dt/1000/24)
    med={k:float(np.median(v)) for k,v in raw.items()}
    print({k:round(v,2) for k,v in med.items() if k.endswith(':4') or ':' not in k})
    result=dict(utc=now(),cpu=platform.processor(),torch=str(torch.__version__),threads=torch.get_num_threads(),
                per_episode_us=med,samples=raw,script=sha(Path(__file__)),train=verify(R/'train'))
    d=R/'bench';d.mkdir()
    write(d/'times.json',result)
    seal(d)
if __name__=='__main__':bench()
