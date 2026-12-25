"""Post hoc decomposition of the fixed fourth-step mixture, no test fitting."""
from ratings import *
import torch
torch.set_num_threads(1)
def before(name,seed,x,y,w):
    st=torch.load(R/'train'/f'{name}_{seed}.pt',map_location='cpu',weights_only=True)
    g=x.transpose(0,2,1)@x
    f=y[:,None]@x
    old=w;prev=1.
    for k,(b,r,s,t,c,d) in enumerate(st['tab'].numpy().astype(float)[:4]):
        z=((1-abs(w))**2).mean(-1,keepdims=True)+.05
        l=np.exp(np.clip(b+r*np.log(z)+s*np.log(z/prev),-5,4));prev=z
        q=w if name=='Local' else w+.95*np.tanh(d)*(w-old)
        target=np.tanh(q/np.exp(np.clip(t,-4,3)))
        # Solve in support space by Woodbury.
        residual=y[:,None,:]-target@x.transpose(0,2,1)
        adjust=np.linalg.solve((x@x.transpose(0,2,1))[:,None]+l[:,:,:,None]*np.eye(12),residual[...,None]).squeeze(-1)
        old,w=w,target+adjust@x
    u=w-.5/(1+np.exp(-c))*(target-q) if name=='Local' else w
    gain,off,temp=st['read'].numpy().astype(float)[2]
    score=-.5*np.exp(temp)*((u@x.transpose(0,2,1)-y[:,None])**2).sum(-1)
    prob=np.exp(score-score.max(1,keepdims=True))
    mix=np.exp(gain)*(u*prob[...,None]).sum(1)/prob.sum(1,keepdims=True)
    return old,target,mix
def compute():
    frozen()
    manifests={k:verify(R/k) for k in ['support','out','analysis','train','review']}
    rep=dict(np.load(R/'input'/'fixed.npz'));sup=dict(np.load(R/'support'/'context.npz'))
    X=rep['X'];base=rep['b'];xx=sup['x'];yy=sup['y'];w=sup['w'].astype(float)
    n=sup['n'];idx=np.repeat(np.arange(len(n)),n)
    q=sup['q'];ix=np.r_[0,n.cumsum()[:-1]]
    def avg(z):return (np.add.reduceat(z,ix)/n).mean()
    _,sv,vt=np.linalg.svd(xx,full_matrices=False)
    mask=sv>sv[:,:1]*1.e-9
    def null(a):return a-((a@vt.transpose(0,2,1))*mask[:,None])@vt
    labels=data()[sup['usr'][idx],q]
    def pred(c):return np.einsum('ij,ij->i',X[q],c[idx,1:])+base[q]+c[idx,0]
    out={}
    for seed in S:
        def read(key):
            with np.load(R/'out'/f'{key}_{seed}.npz') as f:return f['coeff'][2].astype('d')
        a=read('PC')
        l,t,ml=before('Local',seed,xx,yy,w)
        _,d,md=before('Dynamic',seed,xx,yy,w)
        worst=max(abs(ml-read('Local')[:,1:]).max(),abs(md-read('Dynamic')[:,1:]).max())
        assert worst<1.e-4
        span=null(np.concatenate([l,t,d],1))
        _,s,vt0=np.linalg.svd(span,full_matrices=False)
        keep=s>s[:,:1]*1.e-9
        az=null(a[:,None,1:])
        e=(az-((az@vt0.transpose(0,2,1))*keep[:,None])@vt0)[:,0]
        orth=abs(np.einsum('bnd,bd->bn',span,e)).max()
        obs=abs(np.einsum('bnd,bd->bn',xx,e)).max()
        assert max(orth,obs)<1.e-6
        size=np.linalg.norm(e,axis=-1)
        comp=dict(rank=keep.sum(1).mean(),min_norm=size.min(),mean_norm=size.mean(),median_norm=np.median(size),orth_error=orth,
                  support_error=obs,coeff_replay_error=worst,frac=float((e**2).sum()/(az**2).sum()))
        for name in ['Local','Dynamic']:
            b=read(name)
            h=pred(a);j=pred(b);p=h.clip(1,5);r=j.clip(1,5)
            slope=np.divide(p-r,h-j,out=np.zeros_like(p),where=h!=j)
            ce=slope*np.einsum('ij,ij->i',X[q],e[idx])
            v=2*labels-p-r
            t1=avg(v*ce);t2=avg(v*(p-r-ce))
            gap=abs(t1+t2-get(R/'analysis'/'scores.json')[f'{name}_{seed}']['diff'][2][0])
            assert gap<1.e-6
            comp[name]=dict(net=t1,rest=t2,energy=avg(ce**2),sum_error=gap)
        out[str(seed)]=comp
    return dict(hashes=manifests,script=sha(H/'span.py'),plan=sha(H/'SPAN.md'),stats=out)
if __name__=='__main__':
    rec=compute()
    d=R/'span'
    if d.exists():verify(d);assert get(d/'span.json')==rec
    else:d.mkdir();write(d/'span.json',rec);seal(d)
    print(rec['stats'])
