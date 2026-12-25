"""100-step witness. Factor global scale out of tiny positive states, if needed."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.special import expit,erf
from itertools import product
here=Path(__file__).resolve().parent
digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert digest(here/'HORIZON.md')=='8461a30b4732fc22f875a53b767711824def00bc56c071ff2d08041a7b82bcb3'
K=np.array([[1.,0.],[0.,1.],[.001,.002]])
y=np.array([[1.],[1.],[.001]])
Q=np.array([[1.,1.],[1.,-1.]])
W=np.array(list(product(np.linspace(.09,.11,21),np.linspace(.99,1.01,21)))).T
def check(full,policy,ell,temp):
    # Scaled Reset state w = w_rel * exp(logamp) for extremely small states.
    w=W.copy()
    logamp=np.zeros(w.shape[1])
    h=np.zeros((3,w.shape[1]))
    minratio=1.
    diff=0.
    for j in range(100):
        scaled=logamp < -80
        amp=np.exp(np.maximum(logamp,-80))
        z=(K@w)*amp
        r=((abs(z)-y)**2).mean(0)
        tau=temp if temp else (.01*r+1e-6)
        a=z-full*h
        pos=np.maximum(0,(a+2*y)/3)
        neg=np.minimum(0,(a-2*y)/3)
        energy=lambda s:(abs(s)-y)**2+.5*(s-a)**2
        s=neg+expit((energy(neg)-energy(pos))/tau)*(pos-neg)
        s=np.where(abs(a)<=2*y,(a+2*y*np.tanh(2*y*a/(3*tau)))/3,s)
        h=ell*(full*h+s-z)
        beta=np.broadcast_to([0.,8.*(j==0),1e8*(j%10==0),1.e12*(j%2),1.e6*r/(1+r)][policy],r.shape)
        rhs=K.T@(s+h)+w*amp
        diag=beta+2.
        b=np.array([[1.],[2.]])
        alt=(rhs-1.e-6*b*(b.T@rhs)/(diag+5.e-6))/diag
        mat=(K.T@K)[None]+np.eye(2)[None]*(1+beta[:,None,None])
        nxt=np.linalg.solve(mat,rhs.T[:,:,None])[:,:,0].T
        if j in (0,99):
            diff=max(diff,float((abs(nxt-alt)/np.maximum(abs(nxt),1.e-200)).max()))
        if full:
            w=nxt
            if j>=1:
                a2=(K@w-h)[:2]*np.array([[-1],[1]])
                assert np.all((a2>=.12)&(a2<=1.35))
                assert np.all((abs(w)>=.5)&(abs(w)<=1.33))
        else:
            assert np.all(nxt>0)
            sc=nxt.max(0)
            ratio=nxt.min(0)/sc
            minratio=min(minratio,float(ratio.min()))
            assert np.all(ratio>=.09/1.01-(j+1)*32.e-6)
            logamp=np.log(sc)+np.where(scaled,logamp+80,0.)
            w=nxt/sc
    end=w*np.exp(np.maximum(logamp,-700))
    v=Q@end
    out=v*erf(v/(.001*np.sqrt(2)))+.001*np.sqrt(2/np.pi)*np.exp(-.5*(v/.001)**2)
    mse=((out-np.array([[0.],[2.]]))**2).mean(0)
    assert diff<1.e-10
    if full:
        assert abs(end-np.array([[-1.],[1.]])).max()<.0061 and mse.max()<.001
    else:assert mse.min()>=1-1.e-12
    return dict(policy=policy,ell=ell,tau=temp,minratio=None if full else minratio,min_mse=mse.min(),max_mse=mse.max(),relative_diff=diff,smallest_final_log_norm=logamp.min())
full=check(1,1,1.,None)
rr=[check(0,i,l,t) for i in range(5) for l,t in [(0.,1.),(.5,.01),(1.,100.),(1.,None)]]
res=dict(proof=digest(here/'HORIZON.md'),code=digest(__file__),full=full,reset=rr,reset_cases=441*20)
print(full,'reset',min(i['min_mse'] for i in rr),'ratio',min(i['minratio'] for i in rr),min(i['smallest_final_log_norm'] for i in rr))
if len(sys.argv)>1:
    with Path(sys.argv[1]).open('x') as f:json.dump(res,f,indent=1)
else: assert json.loads((here/'horizon.json').read_bytes())==res
