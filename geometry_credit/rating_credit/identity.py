"""Residual-form identity at fixed paths. Training contexts only."""
from ratings import *
def check():
    frozen();verify(R/'train')
    out={}
    for seed in S:
        rec=get(R/'train'/'training.json')[f'PC_{seed}']
        table=np.array(rec['table'])
        with np.load(R/'input'/f'{seed}.npz') as f:
            x,y,w,z,base=[f[k][0].astype('d') for k in ['x','y','w','z','base']]
        def run(form):
            prev=1.;u=w;state=w;answers=[];traj=[]
            gram=x@x.transpose(0,2,1)
            for i,(b,e,r,t,c,_) in enumerate(table):
                err=((1-abs(state))**2).mean(2,keepdims=True)+.05
                l=np.exp(np.clip(b+e*np.log(err)+r*np.log(err/prev),-5,4));prev=err
                g=.5/(1+np.exp(-c));temp=np.exp(np.clip(t,-4,3))
                target=np.tanh(u/temp)
                residual=y[:,None]-target@x.transpose(0,2,1)
                dual=np.linalg.solve(gram[:,None]+l[...,None]*np.eye(12),residual[...,None]).squeeze(-1)
                state=target+dual@x
                if form=='PC':u=state-g*(target-u)
                else:
                    update=(y[:,None]-state@x.transpose(0,2,1))@x
                    u=(1-g)*state+g*u+(g/l)*update
                traj.append(u)
                if i+1 in K:
                    gain,bias,mix=rec['read'][K.index(i+1)]
                    logp=-.5*np.exp(mix)*((u@x.transpose(0,2,1)-y[:,None])**2).sum(2,keepdims=True)
                    p=np.exp(logp-logp.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
                    mem=np.exp(gain)*(p*u).sum(1)
                    answers.append((base+bias+np.einsum('bij,bj->bi',z,mem)).clip(1,5))
            return np.stack(traj),np.stack(answers)
        a,b=run('PC');c,d=run('residual')
        out[str(seed)]=dict(max_center=abs(a-c).max(),max_prediction=abs(b-d).max())
        assert max(out[str(seed)].values())<1.e-11
    return out
if __name__=='__main__':print(check())
