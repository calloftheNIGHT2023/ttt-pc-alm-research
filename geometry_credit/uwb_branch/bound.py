from solver import *
import solver
@torch.no_grad()
def check(seed):
    tr=dict(np.load(R/'input'/'train.npz'))
    ix,counts=np.unique(tr['ids'][:,:5],axis=0,return_counts=True)
    m=trained('PC',seed)
    tab=m.ctrl.numpy()
    lam=np.exp(np.clip([tab[0,0],tab[1,0]+tab[1,1]*np.log(.01)],-9,3))
    beta=1/(1+np.exp(-tab[:2,2]));a=1/(1+np.exp(-tab[0,3]));b=beta/(1+lam)
    records=[]
    for ids,num in zip(ix,counts):
        i=np.where((tr['ids'][:,:5]==ids).all(1))[0][0]
        A=tr['A'][i];Q=tr['Q'][i];x=A.mean(0)
        dist=lambda v:np.linalg.norm(v-x,axis=-1)
        y=dist(A)
        j=(x-A)/y[:,None];jq=(x-Q)/dist(Q)[:,None]
        sv,U=np.linalg.eigh(j.T@j/5)
        data=(torch.from_numpy(A[None]),torch.from_numpy(y[None]),torch.from_numpy(Q[None]))
        for s,v in zip(sv,U.T):
            limit=max(1-2*s-s*s,0)
            cg=1-(b[0]+beta[1])/(1+lam[1])*s+b[1]*(b[0]-a*(beta[0]-b[0]))*s*s
            pc=cg-a*beta[0]*b[1]*s*(1-s)
            ref=pc*(jq@v)
            outs=[]
            native=solver.start
            try:
                for sign in [-1,1]:
                    init=torch.tensor(x+sign*1e-5*v).reshape(1,1,3).expand(1,8,3)
                    solver.start=lambda *_:(init,None,None)
                    outs.append(m(*data,Kmax=2,allsteps=False)[0][0,0].numpy())
            finally:solver.start=native
            gap=abs((outs[1]-outs[0])/2e-5-ref).max()
            assert gap<1e-7,gap
            records.append(dict(stations=ids.tolist(),count=int(num),s=s,lower=limit,g_pc=pc,query_j_rms=np.sqrt(np.mean((jq@v)**2)),
                            strict=bool(abs(pc)<limit and np.linalg.norm(jq@v)>1e-8),numeric_error=gap))
    print(seed,len(records),sum(r['strict'] for r in records),sum(r['count'] for r in records if r['strict']),max(r['numeric_error'] for r in records))
    print([(round(r['s'],4),round(r['lower'],4),round(r['g_pc'],4),round(r['query_j_rms'],3)) for r in records if r['strict']])
    return records
if __name__=='__main__':
    lock()
    result=dict(train=verify(R/'train'),script=sha(H/'bound.py'),theory=sha(H/'BOUND.md'),results={str(s):check(s) for s in SEEDS})
    d=R/'bound'
    if d.exists():verify(d);assert get(d/'bound.json')==result
    else:d.mkdir();write(d/'bound.json',result);seal(d)
