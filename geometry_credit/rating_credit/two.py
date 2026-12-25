"""Post hoc algebraic check using only original PC parameters and training support."""
from ratings import *
def check():
    results={}
    for seed in S:
        table=np.array(get(R/'train'/'training.json')[f'PC_{seed}']['table'])
        with np.load(R/'input'/f'{seed}.npz') as f:x,y,w=[f[k][0].astype('d') for k in ['x','y','w']]
        def ridge(t,l):
            res=y[:,None]-t@x.transpose(0,2,1)
            z=np.linalg.solve((x@x.transpose(0,2,1))[:,None]+l[...,None]*np.eye(12),res[...,None]).squeeze(-1)
            return t+z@x
        def par(i,u,p):
            b,r,s,t,c,_=table[i]
            e=((abs(u)-1)**2).mean(2,keepdims=True)+.05
            return np.exp(np.clip(b+r*np.log(e)+s*np.log(e/p),-5,4)),np.exp(np.clip(t,-4,3)),.5/(1+np.exp(-c)),e
        l,t,g,p=par(0,w,1.)
        h=g*(np.tanh(w/t)-w)
        v=ridge(np.tanh(w/t),l)
        a=g*(1-np.tanh(1/t))
        l2,t2,_,_=par(1,v,p)
        nu=-a/(1+a)
        alt=t2/(1+a)
        pc=np.tanh((v-h)/t2)
        dynamic=np.tanh((v+nu*(v-w))/alt)
        gap=abs(ridge(pc,l2)-ridge(dynamic,l2)).max()
        assert gap<1e-12 and abs(nu)<.95 and np.exp(-4)<alt<np.exp(3)
        results[str(seed)]=dict(alpha=a,nu=nu,temp=alt,max_diff_w2=gap)
    return results
if __name__=='__main__':print(check())
