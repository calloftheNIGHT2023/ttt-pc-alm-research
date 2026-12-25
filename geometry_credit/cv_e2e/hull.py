"""Extra evaluation metric. Never writes mixing coefficients."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
from audit import np,sys,verify,get,interval,sha,write,Path,datetime,timezone,csv,HERE
from scipy.optimize import minimize
def digest():
    return {k:sha(HERE/k) for k in ['HULL.md','hull.py']}
def main(src,d):
    fr=get(src/'hull_freeze.json')
    assert fr['code']==digest() and fr['utc']<get(src/'validation'/'lock.json')['utc']
    pr=src/'prediction'
    mh=verify(pr)
    ah=verify(src/'audit')
    Y=np.load(pr/'answers.npy')
    rng=np.random.default_rng(1218131)
    ix=np.concatenate([rng.integers(a,a+128,(5000,128)) for a in [0,128]],1)
    out={}; rows=[]
    for seed in ['1218101','1218102']:
        with np.load(pr/(seed+'_Reset.npz')) as f: P=f['S0raw']
        with np.load(pr/(seed+'_Full.npz')) as f: F=f['pred']
        den=Y.var(1,ddof=1).clip(min=1e-8)
        a=((F-Y)**2).mean(1)/den
        E=(P-Y[:,:,None])/np.sqrt(64*den[:,None,None])
        G=E.transpose(0,2,1)@E
        ll=[]; uu=[]; fail=0
        for i,H in enumerate(G):
            u=np.ones(32)/32
            res=minimize(lambda v:v@H@v,u,jac=lambda v:2*(H@v),method='SLSQP',
              bounds=[(0.,1.)]*32,constraints=dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones_like(v)),
              options=dict(maxiter=500,ftol=1e-12))
            v=np.maximum(res.x,0.)
            if not np.isfinite(v).all() or v.sum()==0: v=u
            v=v/v.sum()
            f=v@H@v
            l=max(0.,2*(H@v).min()-f-1e-9)
            assert l<=f+1e-11
            fail+=int(not res.success)
            ll.append(l);uu.append(f)
            rows.append([seed,i,l,f,a[i],res.status])
        ll=np.array(ll);uu=np.array(uu)
        out[seed]=dict(lower=ll.mean(),upper=uu.mean(),full=a.mean(),lower_diff=interval(ll-a,ix),
            upper_diff=interval(uu-a,ix),frac=(ll>a).mean(),maxgap=(uu-ll).max(),failures=fail)
        print(seed,out[seed])
    d.mkdir(exist_ok=False)
    write(d/'summary.json',dict(scores=out,pr=mh,audit=ah,freeze=sha(src/'hull_freeze.json')))
    with (d/'hull.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','task','lower','upper','full','status'])
        w.writerows(rows)
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha={p.name:sha(p) for p in d.iterdir()}))
    print(verify(d))
if __name__=='__main__':
    src=Path(sys.argv[1])
    if sys.argv[2]=='freeze':
        assert not (src/'validation').exists() and not (src/'prediction').exists()
        write(src/'hull_freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),code=digest()))
    else:main(src,Path(sys.argv[2]))
