"""Memory fallback only after serial.py has exited. Reproduce three prior arms from stored FP32 parameters."""
from common import *
import zipfile
from scipy.special import expit,softmax
def params(arm,seed,init):
    f=ck(arm,seed,init)
    with zipfile.ZipFile(f) as z:
        assert z.read(f.stem+'/byteorder')==b'little'
        t,v=[np.frombuffer(z.read(f.stem+'/data/'+str(i)),dtype='<f4').astype('float64') for i in range(2)]
    assert t.shape==(500,) and v.shape==(7,)
    return dict(table=t.reshape(100,5).tolist(),v=v.tolist(),gate=[-1.,0.,0.,0.,0.,0.])
def forward(x,s,arm,P,trace):
    B=geometry()[1]
    L,V=np.linalg.eigh(B.T@B)
    v=np.array(P['v'])
    m=x['m'][s,:,None]
    d=(x['d'][s]+np.tanh(v[0])*x['grad'][s])[:,:,None]
    w=x['W'][s]
    r=B.T@d
    base=(m*m).mean(1,keepdims=True)+.01
    prev=base;delta=0.;h=0.;o={}
    for j,(b,e,f,t,c) in enumerate(P['table'],1):
        res=((m-abs(w))**2).mean(1,keepdims=True)+.01
        l=.005+np.exp(np.clip(b+e*np.log(res/base)+f*np.log(res/prev),-7,3))
        prev=res
        q=w+.95*np.tanh(c)*delta if arm=='OldDynamic' else w-h
        target=m*np.tanh(q/(.08+np.exp(np.clip(t,-6,3))))
        raw=.5*expit(c)*(target-q) if arm!='OldDynamic' else 0.
        h=raw if arm=='OldFull' else 0.
        old=w
        w=V@((V.T@(r+l*target))/(L[:,None]+l))
        delta=w-old
        if j==100 or (trace and j in STEPS):
            en=((B@w-d)**2).sum(1)+np.exp(np.clip(v[4],-6,5))*((abs(w)-m)**2).sum(1)
            a=softmax(-np.exp(np.clip(v[3],-5,5))*en,axis=1)
            chain=expit(np.exp(np.clip(v[1],-5,5))*(m+.05)**np.tanh(v[2])*(w-expit(v[5])*raw))
            p=(a[:,None]*chain).sum(2).clip(1e-6,1-1e-6)
            if trace:
                o['p'+str(j)]=p
                o['sd'+str(j)]=chain.std(2)
                o['q'+str(j)]=(w-h).std(2)
    return o|dict(p=p,chain=chain,weight=a,gate=np.zeros_like(p)) if trace else p
def check():
    sel=get(OUT/'selection'/'lock.json')
    with np.load(PRE/'data'/'1218711.npz') as val,np.load(OUT/'selection'/'val.npz') as z:
        x={k:val[k] for k in ['m','d','grad','W']}
        for arm in BASE:
            for seed,init,key in names(arm):
                assert sha(ck(arm,seed,init))==sel['records'][key]['sha']
                P=params(arm,seed,init)
                y=np.concatenate([forward(x,slice(i,i+64),arm,P,False) for i in range(0,768,64)])
                err=float(abs(y-z[key]).max())
                assert err<1e-7,(key,err)
                print('dev',key,err,flush=True)
def test():
    sel=get(OUT/'selection'/'lock.json')
    x=dict(np.load(OUT/'queries'/'input.npz'))
    for arm in BASE:
        d=OUT/('test_'+arm)
        if d.exists():
            verify(d)
            continue
        d.mkdir(exist_ok=False)
        write(d/'freeze.json',dict(utc=now(),parent=sha(OUT/'selection'/'lock.json'),input=sha(OUT/'queries'/'input.npz'),lean=sha(DIR/'lean.py')))
        for seed,init,key in names(arm):
            assert sha(ck(arm,seed,init))==sel['records'][key]['sha']
            P=params(arm,seed,init);z={};tt=[]
            for i in range(0,2048,64):
                s=slice(i,i+64)
                tick=time.perf_counter()
                y=forward(x,s,arm,P,False)
                tt.append(time.perf_counter()-tick)
                out=forward(x,s,arm,P,True)
                np.testing.assert_allclose(y,out['p'],atol=1e-12,rtol=0.)
                for k,v in out.items():z.setdefault(k,[]).append(v)
            np.savez(d/(key+'.npz'),**{k:np.concatenate(v) for k,v in z.items()})
            write(d/(key+'.json'),dict(params=P,times=tt))
            print(key,flush=True)
        seal(d)
if __name__=='__main__':
    check()
    if sys.argv[1:] == ['test']:test()
