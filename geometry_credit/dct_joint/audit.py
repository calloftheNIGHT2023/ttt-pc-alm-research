from settings import *
from scipy.fft import idct
from scipy.special import softmax,expit
from itertools import product
from audit_dct import totals,average
def direct(x,i,arm,p,path=None):
    U=idct(np.eye(8),norm='ortho',axis=0)
    F=np.array([np.outer(U[:,a],U[:,s-a]) for s in [1,2,3] for a in range(s+1)])
    B=np.c_[F[:,0,:],F[:,:,0]].T
    G=B.T@B;I=np.eye(9)
    v=np.array(p['v']);h=p['hyper'];g=p['gate']
    w=x['W'][i];m=x['m'][i,:,None]
    d=x['d'][i,:,None]+np.tanh(v[0])*x['grad'][i,:,None]
    r=B.T@d
    S=np.array(list(product([-1.,1.],repeat=9)))
    a=softmax(-.5*((B@(m*S.T)-d)**2).sum(0)/np.exp(np.clip(h[0],-5,3)))
    mean=a@S
    marginal=np.clip(a@(S>0),1e-6,1-1e-6)
    if arm=='Posterior':return dict(p=marginal,post=marginal),[]
    C=(S.T*a)@S-np.outer(mean,mean)
    var=C.diagonal()
    M=I+np.exp(np.clip(h[1],-4,5))*(np.diag(var) if arm=='Diag' else C)
    def read(w,raw):
        chi=((B@w-d)**2).sum(0)+np.exp(np.clip(v[4],-6,5))*((abs(w)-m)**2).sum(0)
        a=softmax(-np.exp(np.clip(v[3],-5,5))*chi)
        gain=np.exp(np.clip(v[1],-5,5))*(m+.05)**np.tanh(v[2])
        z=expit(gain*(w-expit(v[5])*raw))
        return np.clip(z@a,1e-6,1-1e-6),z,a
    out=dict(var=var,post=marginal);ls=[]
    if arm not in ITER:
        l=.005+np.exp(v[6])
        w=np.linalg.solve(G+I*l,r+(l*w if arm=='MultiClosed' else 0))
        f,z,a=read(w,0)
        start=f;z4=z;a4=a;beta=np.zeros(9)
        out.update(p1=f,sd25=z.std(1))
    else:
        motion=arm in ['Dynamic','DynJoint']
        old=0.;base=(m*m).mean()+.01;prev=base
        for j,(b,e,f0,t,c) in enumerate(p['table'],1):
            res=((m-abs(w))**2).mean(0)+.01
            l=.005+np.exp(np.clip(b+e*np.log(res/base)+f0*np.log(res/prev),-7,3)) if path is None else path[j-1]
            ls.append(l);prev=res
            q=w+.95*np.tanh(c)*old if motion else w-old
            target=m*np.tanh(q/(.08+np.exp(np.clip(t,-6,3))))
            before=w
            if not motion:
                gamma=.5*expit(c)
                act=gamma*q+(1-gamma)*target
                raw=(act-q)*(gamma/(1-gamma))
                target=act+raw
            w=np.linalg.solve(G+l[:,None,None]*I,(r+l*target).T[:,:,None])[:,:,0].T
            signal=w-before if motion else raw
            old=np.linalg.solve(M,signal) if j>=5 and arm in ['Diag','Joint','DynJoint'] else (0. if arm=='Reset' else signal)
            if j==5 and arm=='Joint':
                corr=G@old+l*old
                vec=w-old-target
                dl=np.maximum(-l,(vec*corr).sum(0)/np.maximum(1e-24,(vec*vec).sum(0)))
                out['ratio']=np.linalg.norm(corr-dl*vec,axis=0)/np.maximum(1e-20,np.linalg.norm(corr,axis=0))
            if j in [1,4,25,100]:
                f,z,a=read(w,0. if motion else raw)
                if j==1:out['p1']=f
                if j==4:start=f;z4=z;a4=a
                if j==25:out['sd25']=z.std(1)
        beta=expit(g[0]+g[1]*z4.std(1)+g[2]*z.std(1)+g[3]*abs(f-start)+g[4]*abs(2*f-1)+g[5]*np.log1p(m[:,0])+h[2]*var)
    mix=(1-beta)*f+beta*start
    omega=expit(h[3]+h[4]*var+h[5]*abs(mix-marginal))
    final=np.clip((1-omega)*mix+omega*marginal,1e-6,1-1e-6)
    out.update(p4=start,z4=z4,a4=a4,p100=f,z100=z,a100=a,beta=beta,omega=omega,mix=mix,p=final)
    return out,ls
def main():
    sel=get(OUT/'lock'/'selection.json')
    assert sel['parent']==verify_plan() and sel['utc']<get(OUT/'queries'/'freeze.json')['utc']
    for k,h in sel['sha'].items():assert sha(DIR/k)==h
    x=dict(np.load(OUT/'queries'/'input.npz'))
    np.testing.assert_array_equal(x['ids'],np.random.default_rng(1218721).permutation(10000)[4096:6144])
    np.testing.assert_array_equal(abs(x['W']),np.broadcast_to(x['m'][:,:,None],x['W'].shape))
    with np.load(PRE/'data'/'1218711.npz') as vx,np.load(OUT/'lock'/'dev.npz') as z:
        for k,v in sel['records'].items():
            assert abs(average(totals(z[k],vx['Y'])[0])[0]-v['loss'])<1e-10
    parents={};errors={}
    for arm in ALL:
        d=OUT/('test_'+arm)
        parents[arm]=verify(d)
        assert get(d/'freeze.json')['inp']==sha(OUT/'queries'/'input.npz')
        for seed,init,k in names(arm):
            p=get(d/(k+'.json'))['params']
            with np.load(d/(k+'.npz')) as z:
                cache={n:z[n][[0,1024]] for n in z.files}
                for idx,i in enumerate([0,1024]):
                    out,ls=direct(x,i,arm,p)
                    items=[('',out)]
                    if arm=='Joint':items+=[(a+'_',direct(x,i,a,p,ls)[0]) for a in SWAPS]
                    for prefix,vals in items:
                        err=max(float(np.abs(cache[prefix+n][idx]-v).max()) for n,v in vals.items())
                        errors[k+prefix]=max(err,errors.get(k+prefix,0))
        print(arm,max(errors.values()),flush=True)
    assert max(errors.values())<1e-7
    d=OUT/'replay';d.mkdir(exist_ok=False)
    write(d/'checks.json',dict(utc=now(),parents=parents,errors=errors,lock=verify(OUT/'lock')))
    seal(d)
if __name__=='__main__':main()
