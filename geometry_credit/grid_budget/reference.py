from grid import *
from scipy.special import softmax
from scipy.fft import dctn,idctn
def direct(y,w,arm,params,path=None):
    V=params['globals']
    f=y[None]*np.exp(np.clip(V[0],-4,4))
    L=J*(2-2*np.cos(np.pi*np.arange(N)/N))
    G=L[:,None]+L[None,:]
    def solve(rhs,lam):
        return idctn(dctn(rhs,axes=(-2,-1),norm='ortho')/(G+lam),axes=(-2,-1),norm='ortho')
    def read(q,j):
        a,b=params['read'][j]
        p=expit(np.exp(np.clip(a,-5,5))*q);x=2*p-1
        score=((x*f).sum((1,2))+J*((x[:,1:]*x[:,:-1]).sum((1,2))+(x[:,:,1:]*x[:,:,:-1]).sum((1,2))))/N
        return (softmax(score*np.exp(np.clip(b,-5,4)))[:,None,None]*p).sum(0)
    if arm in ['Closed','MultiClosed']:
        l=np.exp(np.clip(V[1],-5,4))
        a=solve(f+l*w if arm=='MultiClosed' else f,l)
        return np.stack([read(a,i) for i in range(5)]),[]
    prev=1.;h=0.;old=w;ls=[];out=[]
    for j,(b,e,k,t,c) in enumerate(params['table']):
        res=((1-abs(w))**2).mean((1,2),keepdims=True)+.05
        l=np.exp(np.clip(b+e*np.log(res)+k*np.log(res/prev),-5,4)) if path is None else path[j]
        ls.append(l);prev=res
        q=w+.95*np.tanh(c)*(w-old) if arm=='Dynamic' else w-h
        target=np.tanh(q/np.exp(np.clip(t,-4,3)))
        gamma=.5*expit(c)
        activity=gamma*q+(1-gamma)*target
        r=gamma/(1-gamma)*(activity-q)
        old,w=w,solve(f+l*(activity+r),l)
        h=r if arm=='PC' else 0.
        if j+1 in K:out.append(read(w-r if arm in ['PC','Local'] else w,len(out)))
    return np.stack(out),ls
def edge_bp(image):
    # independent edge list using sender / receiver indices
    n=N*N
    a,b=np.where(np.triu(np.abs(np.arange(n)[:,None]-np.arange(n))==N))
    i=np.arange(n);i=i[i%N<N-1]
    start=np.r_[a,i,b,i+1];end=np.r_[b,i+1,a,i]
    vals=np.zeros(len(start));out=[]
    for k in range(1,17):
        h=image.flatten()+np.bincount(end,weights=vals,minlength=n)
        u=h[start]-np.roll(vals,len(vals)//2)
        vals=.5*(np.logaddexp(J+u,-J-u)-np.logaddexp(-J+u,J-u))
        if k in K:out.append(expit(2*(image.flatten()+np.bincount(end,weights=vals,minlength=n))).reshape(N,N))
    return np.stack(out)
def prefix(y,k):
    incoming=np.zeros((4,*y.shape))
    out=[]
    for j in range(1,k+1):
        z=np.arctanh(np.tanh(J)*np.tanh((y+incoming.sum(0))[None]-incoming))
        incoming[0,:,1:]=z[1,:,:-1]
        incoming[1,:,:-1]=z[0,:,1:]
        incoming[2,:,:,1:]=z[3,:,:,:-1]
        incoming[3,:,:,:-1]=z[2,:,:,1:]
        if j in K:out.append(expit(2*(y+incoming.sum(0))))
    return np.stack(out)
def measure(fn):
    fn();tt=[]
    for j in range(7):
        t=time.perf_counter();fn();tt.append((time.perf_counter()-t)*1e3/16)
    return tt
def main():
    h=verify(R/'pred');sel=get(R/'lock'/'selection.json')
    for k,v in sel['sha'].items():assert sha(DIR/k)==v
    with np.load(R/'queries'/'input.npz') as z:
        y=z['y'];w=z['w']
        assert np.all(abs(w)==1)
        np.testing.assert_array_equal(z['ids'],np.random.default_rng(1218721).permutation(10000)[6144:6656])
    pars=get(R/'pred'/'params.json')
    err={}
    for arm in ARMS:
        for task,s,k in jobs(arm):
            with np.load(R/'pred'/(k+'.npz')) as z:
                for i in [0,256]:
                    a,ls=direct(y[i],w[i],arm,pars[k]['params'])
                    vals={'native':a}
                    if arm=='PC':
                        for ab in ['Reset','Local']:vals[ab]=direct(y[i],w[i],ab,pars[k]['params'],path=ls)[0]
                    for n,p in vals.items():err[k+n]=max(err.get(k+n,0.),float(abs(p-z[n][:,i]).max()))
    with np.load(R/'pred'/'baselines.npz') as z:
        for i in [0,256]:err['bp'+str(i)]=float(abs(z['sumproduct'][:,i]-edge_bp(y[i])).max())
    assert max(err.values())<1e-7,err
    d=R/'reference';d.mkdir(exist_ok=False)
    t=time.perf_counter()
    p=oracle(y)
    cost=time.perf_counter()-t
    reverse=np.concatenate([exact(y[i:i+8].transpose(0,2,1)).transpose(0,2,1) for i in range(0,len(y),8)])
    consistency=float(abs(reverse-p).max())
    assert consistency<1.e-10
    bench={k:measure(lambda:prefix(y[:16],k)) for k in K}
    bench['exact']=measure(lambda:exact(y[:16]))
    np.save(d/'posterior.npy',p)
    write(d/'checks.json',dict(utc=now(),parent=h,replay=err,transpose=consistency,seconds=cost,ms=bench))
    seal(d);print('replay',max(err.values()),'exact',consistency,flush=True)
if __name__=='__main__':main()
