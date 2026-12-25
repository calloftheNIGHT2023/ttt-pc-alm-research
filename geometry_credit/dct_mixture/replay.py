"""Independent recurrence with direct normal equation solves, no torch."""
from common import *
from scipy.fft import idct
from scipy.special import expit,softmax
def raw(x,i,arm,params,path=None):
    old=arm.startswith('Old')
    arm=arm.removeprefix('Old')
    v=np.array(params['v']);g=np.array(params['gate'])
    U=idct(np.eye(8),norm='ortho',axis=0)
    F=np.array([np.outer(U[:,u],U[:,s-u]) for s in [1,2,3] for u in range(s+1)])
    B=np.c_[F[:,0,:],F[:,:,0]].T
    G=B.T@B
    m=x['m'][i,:,None]
    d=x['d'][i,:,None]+np.tanh(v[0])*x['grad'][i,:,None]
    r=B.T@d
    w=x['W'][i].copy()
    scale=(m+.05)**np.tanh(v[2])*np.exp(np.clip(v[1],-5,5))
    def read(w,h):
        e=((B@w-d)**2).sum(0)+np.exp(np.clip(v[4],-6,5))*((abs(w)-m)**2).sum(0)
        a=softmax(-np.exp(np.clip(v[3],-5,5))*e)
        p=expit(scale*(w-expit(v[5])*h))
        return np.clip(p@a,1e-6,1-1e-6),p.std(1),p,a
    if arm in CLOSED:
        l=.005+np.exp(v[6])
        w=np.linalg.solve(G+l*np.eye(9),r+(l*w if arm=='MultiClosed' else 0))
        p,sd,c,a=read(w,0.)
        return dict(p=p,p4=p,p100=p,chain=c,weight=a),[]
    base=(m*m).mean()+.01;prev=base
    h=0.;delta=0.;seq=[];res={}
    for j,(b,e,f,t,c) in enumerate(params['table']):
        err=((abs(w)-m)**2).mean(0)+.01
        l=.005+np.exp(np.clip(b+e*np.log(err/base)+f*np.log(err/prev),-7,3)) if path is None else path[j]
        prev=err;seq.append(l)
        q=w+.95*np.tanh(c)*delta if arm.startswith('Dynamic') else w-h
        target=m*np.tanh(q/(.08+np.exp(np.clip(t,-6,3))))
        before=w
        if arm.startswith('Dynamic'):
            cur=0.
        else:
            gamma=.5*expit(c)
            act=gamma*q+(1-gamma)*target
            cur=gamma/(1-gamma)*(h+act-w)
            target=act+cur
            h=0. if arm=='Reset' else cur.mean(1,keepdims=True) if arm=='Shared' and j>=4 else cur
        w=np.linalg.solve(G+l[:,None,None]*np.eye(9),(r+l*target).T[:,:,None])[:,:,0].T
        delta=w-before
        if arm=='DynamicMean' and j>=4:delta=delta.mean(1,keepdims=True)
        if j+1 in STEPS:
            p,sd,chain,a=read(w,cur)
            res['p'+str(j+1)]=p
            res['sd'+str(j+1)]=sd
            if j==3:p4=p;early=sd
    t=np.array([np.ones(9),early,sd,abs(p4-p),abs(2*p-1),np.log1p(m[:,0])])
    gate=expit(g@t) if not old else np.zeros(9)
    return res|dict(p=p+gate*(p4-p),gate=gate,chain=chain,weight=a),seq
def check():
    sel=get(OUT/'selection'/'lock.json')
    x=dict(np.load(OUT/'queries'/'input.npz'))
    sample=np.random.default_rng(1218721).permutation(10000)
    np.testing.assert_array_equal(x['ids'],sample[2048:4096])
    assert len(set(x['ids']))==2048
    assert (abs(x['W'])==x['m'][:,:,None]).all()
    errors={};parents={}
    for arm in ALL:
        tr=OUT/('test_'+arm)
        parents[arm]=verify(tr)
        assert get(tr/'freeze.json')['input']==sha(OUT/'queries'/'input.npz')
        for seed,init,key in names(arm):
            p=get(tr/(key+'.json'))['params']
            assert sha(ck(arm,seed,init))==sel['records'][key]['sha']
            with np.load(tr/(key+'.npz')) as z:
                for i in [0,1024]:
                    a,l=raw(x,i,arm,p)
                    for suffix,b in [('',a)]+[(s+'_',raw(x,i,s,p,l)[0]) for s in forks(arm)]:
                        e=max(float(np.abs(z[suffix+k][i]-v).max()) for k,v in b.items())
                        errors[key+suffix]=max(e,errors.get(key+suffix,0.))
        print(arm,max(errors.values()),flush=True)
    assert max(errors.values())<1e-7
    dest=OUT/'replay'
    dest.mkdir(exist_ok=False)
    write(dest/'checks.json',dict(utc=now(),parents=parents,errors=errors))
    seal(dest)
if __name__=='__main__':check()
