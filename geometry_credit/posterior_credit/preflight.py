from run import *
import audit
import itertools
def main():
    require(sha(P/"PROTOCOL.md")=="2ac4703d8962324e2271435165f461c06c7521bda061d8c6ff9df9200c71d963","protocol")
    require(sha(P/"THEORY.md")=="3fa6414ab57d283790c5e80ccbdc99119f56f003f8e00d76f95abbe05711398d","theory")
    g=np.random.default_rng(122400)
    errors={}
    for n in (8,12):
        data,y=batch(122400,n,0,3)
        xx,yy=audit.generate(122400,n,0,3)
        for v,z in zip((*data,y),(*xx,yy)):audit.check(v.numpy(),z)
        for name in ARMS:
            p=params(name)
            p.data.copy_(torch.tensor(g.normal(0,.15,p.numel())))
            d=torch.tensor(g.normal(size=p.numel()))
            d/=d.norm()
            a,z=model(name,p,*data)
            v,u=audit.solve(name,p.detach().numpy(),*xx)
            e=[audit.check(a.detach().numpy(),v)]
            if z is not None:e.append(audit.check(z.detach().numpy(),u))
            if name in ("Adaptive","Fixed"):
                b,r=model(name,p,*data,activity=True)
                e.extend([audit.check(b.detach().numpy(),v),audit.check(r.detach().numpy(),u)])
            (a-y).square().mean().backward()
            def loss(j):return float((model(name,p.detach()+d*j,*data)[0]-y).square().mean())
            fd=(loss(1e-6)-loss(-1e-6))/2e-6
            e.append(audit.check(np.array(fd),np.array(float(p.grad@d)),1e-6))
            errors[f"{n}_{name}"]=e
        X,v,T=[x[0] for x in xx[:3]]
        C=np.linalg.inv(X@X.T/4+.09*np.eye(n))
        R=T@X.T/4
        t=np.array(list(itertools.product([1,-1],repeat=n)))*v
        mean=t@C@R.T
        var=np.diag(T@T.T/4+.09*np.eye(len(T))-R@C@R.T)
        weights=torch.softmax(torch.tensor(-.5*((t@C)*t).sum(1)),0)
        full=(weights@fold(torch.tensor(mean),torch.tensor(var**.5))).numpy()
        errors[str(n)]=audit.check(full,audit.exact(X,v,T)[-1])
    E.mkdir(exist_ok=True)
    write("preflight.json",dict(utc=now(),sources=freeze(),errors=errors))
    print(errors)
if __name__=="__main__":main()
