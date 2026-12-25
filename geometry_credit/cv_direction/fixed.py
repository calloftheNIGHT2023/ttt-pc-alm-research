"""Fixed point elimination. No extra parameters and no query labels."""
from data import *
def fixed(m,sp,y):
    K,Q,w,L=sp
    v=m.phi
    scale=L.mean(1,keepdim=True)
    ell,lo,hi=v[2:5].sigmoid().unbind()
    dm=lo/(1-ell*lo)
    dp=hi/(1-ell*hi)
    c=torch.maximum(dm,dp).clamp_min(1.)
    mu,p=scale*v[0].exp()/c,scale*v[1].exp()
    b=(v[5]*y.mean(1,keepdim=True)).unsqueeze(-1)
    y=y.unsqueeze(2)
    prev=torch.ones_like(b)
    for bias,d,f in m.table.unbind():
        z=K@w+b
        r=(z-y).square().mean(1,keepdim=True)+1e-6
        gamma=scale*(bias+d*r.log()+f*(r/prev).log()).clamp(-16,5).exp()
        prev=r
        u=torch.where(y*z<1,dm,dp)/c
        t=z+u*(y-z)
        w=(K.mT@(t-b)+(p+gamma)*w)/(L+mu+p+gamma)
    r=(K@w+b-y).square().mean(1)
    weights=torch.softmax(-v[7].exp()*r,dim=1)
    return (weights[:,None]*(v[6].exp()*(Q@w+b))).sum(2)
def converged(m,K,Q,y):
    v=m.phi
    ell,lo,hi=v[2:5].sigmoid().unbind()
    dm=lo/(1-ell*lo)
    dp=hi/(1-ell*hi)
    out=[];audit=[]
    I=torch.eye(64,dtype=K.dtype)
    for x,q,t in zip(K,Q,y):
        b=v[5]*t.mean()
        mu=x.square().sum()/64*v[0].exp()
        w=torch.zeros(64,dtype=x.dtype)
        def obj(u):
            z=x@u+b
            D=torch.where(t*z<1,dm,dp)
            return (D@(z-t).square()+mu*u.square().sum())*.5
        for step in range(50):
            z=x@w+b
            D=torch.where(t*z<1,dm,dp)
            grad=x.T@(D*(z-t))+mu*w
            if grad.norm()<1e-9:break
            direction=torch.linalg.solve(x.T@(D[:,None]*x)+mu*I,grad)
            rate=1.
            f0=obj(w)
            for _ in range(24):
                if obj(w-rate*direction)<=f0-1e-4*rate*(grad@direction)+1e-13:break
                rate*=.5
            else:break
            w=w-rate*direction
        z=x@w+b
        D=torch.where(t*z<1,dm,dp)
        grad=x.T@(D*(z-t))+mu*w
        audit.append([step+1,grad.norm().item()])
        out.append(v[6].exp()*(q@w+b))
    return torch.stack(out),torch.tensor(audit,dtype=K.dtype)
