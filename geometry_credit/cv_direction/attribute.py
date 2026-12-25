"""Attribution only. No labels for the queries in this script."""
from data import *
from fixed import fixed
import copy
def same(m,j):
    a=copy.deepcopy(m)
    a.phi[3:5]=m.phi[j]
    return a
def reset(m,D,c):
    a=copy.deepcopy(m)
    a.phi[0]-=c.log()
    a.phi[2]=0
    a.phi[3:5]=torch.logit(D/(1.5*c))
    return a
def block(m,sp,y,check):
    K,Q,w,L=sp
    v=m.phi
    b=v[5]*y.mean(1,keepdim=True)
    mu=L.mean(1,keepdim=True)*v[0].exp()
    ell,lo,hi=v[2:5].sigmoid().unbind()
    D=torch.stack([lo,hi])/(1-ell*torch.stack([lo,hi]))
    c=D.max().clamp_min(1.)
    out={}
    if check:
        f=fixed(m,sp,y)
        h=reset(m,D,c)(sp,y,'Reset')
        torch.testing.assert_close(f,h,rtol=1e-10,atol=1e-10)
        for j in [3,4]:
            a=same(m,j)
            assert a.phi[3]==a.phi[4]
            t=a(sp,y,'Full')
            assert torch.isfinite(t).all()
            torch.testing.assert_close(m(sp,y,'Full'),-m((K,Q,-w,L),-y,'Full'),rtol=1e-10,atol=1e-10)
    t=(y-b).unsqueeze(-1)
    def closed(d):return (K.mT@t)/(L+mu/d)
    def read(u):return v[6].exp()*((Q@u).squeeze(2)+b)
    for j,name in enumerate(['lo','hi']):
        out[name]=read(closed(D[j]))
        out[name+'100']=same(m,j+3)(sp,y,'Full')
    # Convex solution. Refit on each active set. Check the final gradient directly.
    u=torch.zeros_like(w[:,:,:1])
    I=torch.eye(64,dtype=K.dtype)
    for it in range(50):
        mask=(K@u+b[:,:,None])*y[:,:,None]<1
        d=torch.where(mask,D[0],D[1])
        r=t-K@u
        g=K.mT@(d*r)-mu*u
        if float(g.norm(dim=1).max())<1e-9:break
        direction=torch.linalg.solve(K.mT@(d*K)+mu*I,g)
        def val(a):
            z=K@a
            weight=torch.where(y[:,:,None]*(z+b[:,:,None])<1,D[0],D[1])
            return (weight*(t-z).square()).sum(1,keepdim=True)+mu*a.square().sum(1,keepdim=True)
        rate=torch.ones_like(mu)
        for k in range(24):
            cand=u+direction*rate
            ok=val(cand)<=val(u)-2.e-4*rate*(g*direction).sum(1,keepdim=True)+1.e-12
            if ok.all():break
            rate=torch.where(ok,rate,.5*rate)
        assert ok.all()
        u=cand
    assert float(g.norm(dim=1).max())<1e-8
    bar=d.mean(1,keepdim=True)
    a=closed(bar)
    error=((L+mu/bar)*(u-a)-K.mT@((d/bar-1)*r)).norm(dim=1)
    assert error.max()<1.e-7
    out['bar']=read(a)
    out['star']=read(u)
    out['angle']=torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(u,a,dim=1).clamp(-1,1)))
    out['above']=(~mask).double().mean(1)
    out['residual']=error
    out['grad']=g.norm(dim=1)
    return out
def run():
    rec=get(ROOT/'lock'/'lock.json')
    verify(ROOT/'lock')
    dest=ROOT/'attribution'
    dest.mkdir(exist_ok=False)
    write(dest/'freeze.json',dict(utc=now(),lock=sha(ROOT/'lock'/'lock.json'),sha={k:sha(HERE/k) for k in ['MECHANISM.md','attribute.py']}))
    models={}
    for key,item in rec['picks'].items():
        if '_Full_' not in key:continue
        pt=ROOT/key.rsplit('_',1)[0]/item['file']
        assert sha(pt)==item['hash']
        models[key]=ck(pt)
    F=features('train')
    for name,m in models.items():
        sp,y,_=spec(F,name.split('_')[0],task(F,streams(SEEDS[0])))
        block(m,sp,y,True)
    write(dest/'preflight.json',dict(utc=now(),reparameterization='ok',direction='ok'))
    items={}
    for geo in GEOS:
        pr=ROOT/('test_'+geo)
        verify(pr)
        with np.load(pr/'pred.npz') as src:
            X,Q,w,y=[torch.from_numpy(src[k]) for k in ['K','Q','W','y']]
            for i in range(0,256,8):
                s=slice(i,i+8)
                sp=old.k.spectral(X[s],Q[s],w[s])[:4]
                for name,m in models.items():
                    if not name.startswith(geo+'_'):continue
                    for field,value in block(m,sp,y[s],False).items():
                        items.setdefault(name+'_'+field,[]).append(value.numpy())
            for key in models:
                if key.startswith(geo+'_'):
                    np.testing.assert_allclose(np.concatenate(items[key+'_star']),src[key+'_exact'],atol=1.e-8,rtol=1.e-9)
        print(geo,'ok',flush=True)
    np.savez(dest/'attr.npz',**{k:np.concatenate(v) for k,v in items.items()})
    seal(dest)
if __name__=='__main__':
    with torch.no_grad():run()
