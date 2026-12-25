"""Check raw formulas and native q1 kernels before opening any new task."""
from study import *
import tempfile,runpy
from scipy.integrate import quad
import torch

def main():
    OUT.mkdir(exist_ok=True)
    require(not (OUT/"preflight.json").exists(),"already checked")
    require(sha(ROOT/"PROTOCOL.md")=="573dde6aeb7add51b031bc314178212b9cb1f1d7a2f1daa620f51b94b560098d","plan")
    require(sha(ROOT/"THEORY.md")=="a861437b01f21312fdcaef2060f69e4867611f9f283f9f55deefdd52f4a0c6b2","theory")
    require(sha(NATIVE)=="4f03b14a8cff2682b5cafd7b6b6784cc2cb11d91f9a59a33ffc5da1655dc5c94","native")
    require(sha(TEST)==CHECK,"feature")
    torch.set_num_threads(1)
    previous=sys.argv
    with tempfile.TemporaryDirectory() as temp:
        sys.argv=[str(NATIVE),"--device","cpu","--exps","kernel_only","--out",str(Path(temp)/"noop")]
        try:
            lib=runpy.run_path(str(NATIVE))
        finally:
            sys.argv=previous
    gen=np.random.default_rng(122300)
    k=gen.normal(size=(5,36,D))
    y=abs(gen.normal(size=(5,36)))
    w=gen.normal(size=(5,D,1))*.15
    _,_,p=pilot(k,y,w)
    K,Y,W=map(torch.from_numpy,(k,y,w[:,:,0]))
    a=lib["alm"](K,Y,W,48,v=.1).numpy()
    err={"native_alm":float(np.max(abs(p[:,:,0]-a)))}
    ans=w
    for _ in range(16):
        ans=op(k)@inverse(y[:,:,None],k@ans,.25,"inner")
    err["native_em"]=float(np.max(abs(ans[:,:,0]-lib["em"](K,Y,W,16,.25).numpy())))
    phi=lambda t:np.exp(-t*t/2)/np.sqrt(2*np.pi)
    for sd in (.2,.5):
        at=np.arctan(sd)/np.pi
        err["atom"+str(sd)]=abs(at-2*quad(lambda t:ndtr(-t/sd)*phi(t),0,12,epsabs=1e-12)[0])
        scale=2*(sd+np.arctan(1/sd))/np.pi
        err["oracle"+str(sd)]=abs(2+sd*sd-2*scale-2*quad(lambda m:(2*m*m+sd*sd-2*m*read(m,sd)[0])*phi(m),0,12)[0])
        for m in (-1.,-.2,.1,.7):
            val=read(m,sd)
            for j,fn in enumerate((abs,lambda z:max(0,z))):
                ref=quad(lambda t:fn(abs(m)+sd*t)*phi(t),-12,12,points=[-abs(m)/sd])[0]
                err[f"mean_{sd}_{m}_{j}"]=abs(val[j]-ref)
            z0=inverse(np.array([0.]),np.array([m]),sd**2,"outer")[0]
            val0=ndtr(-abs(m)/sd)*z0+np.sign(m)*val[1]
            err[f"censor_{sd}_{m}"]=abs(val0-m)
    require(max(err.values())<1e-8,err)
    write(OUT/"preflight.json",dict(utc=now(),passed=True,errors=err,native=sha(NATIVE),
           torch=torch.__version__,python=sys.version.split()[0],numpy=np.__version__,source=source()))
    print("PASS",max(err.values()),err["native_alm"],err["native_em"])
if __name__=="__main__":
    main()
