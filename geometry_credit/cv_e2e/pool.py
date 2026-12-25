"""Post hoc diagnosis of a failed interaction prediction. Existing outputs only."""
from hull import minimize
from audit import np,sys,verify,get,interval,sha,write,Path,datetime,timezone,csv,HERE,wt
def bounds(H):
    u=np.ones(32)/32
    res=minimize(lambda v:v@H@v,u,jac=lambda v:2*(H@v),method='SLSQP',
       bounds=[(0.,1.)]*32,constraints=dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones_like(v)),
       options=dict(maxiter=500,ftol=1e-12))
    v=np.maximum(res.x,0.)
    if not np.isfinite(v).all() or v.sum()==0:v=u
    v=v/v.sum()
    top=v@H@v
    return max(0.,2*(H@v).min()-top-1e-9),top,int(not res.success)
src=Path(sys.argv[1]);pr=src/'prediction';d=src/'pool'
assert sha(HERE/'POOL_PROTOCOL.md')=='10513fa6c268ad80ba2d929685a1a80c144b92869a34e66d1782a2daeb4a4b92'
hashes={stage:verify(src/stage) for stage in ['prediction','audit','hull']}
d.mkdir(exist_ok=False)
write(d/'freeze.json',dict(time=datetime.now(timezone.utc).isoformat(),files={f:sha(HERE/f) for f in ['POOL_PROTOCOL.md','pool.py']},sources=hashes))
report=get(src/'audit'/'summary.json')
old=get(src/'hull'/'summary.json')
Y=np.load(pr/'answers.npy')
den=Y.var(axis=1,ddof=1).clip(min=1e-8)
rng=np.random.default_rng(1218131)
ix=np.concatenate([rng.integers(a,a+128,(5000,128)) for a in [0,128]],1)
rows=[]; records={}; out={}
for name in report['metadata']:
    z=dict(np.load(pr/(name+'.npz')))
    native='S1' if name.endswith('Full') else 'S0'
    for arm in ['S0','S1','H0','H1']:
        P=z[arm+'raw']
        w=wt(z[arm+'rss'],np.exp(z['phi'][-1]))
        np.testing.assert_allclose(w,z[arm+'weights'],atol=1e-12)
        pred=(w[:,None]*P).sum(2)
        if arm==native:np.testing.assert_allclose(pred,z['pred'],atol=1e-12)
        W=((pred-Y)**2).mean(1)/den
        assert abs(W.mean()-report['means'][name+'_'+arm]['W32'])<1e-10
        e=(P-Y[:,:,None])/np.sqrt(64*den[:,None,None])
        G=e.transpose(0,2,1)@e
        single=np.diagonal(G,axis1=1,axis2=2).min(1)
        L,U,bad=np.array([bounds(H) for H in G]).T
        assert (L<=U+1e-10).all() and (L<=W+1e-10).all()
        if name.endswith('Reset') and arm=='S0':
            assert abs(L.mean()-old['scores'][name.split('_')[0]]['lower'])<1e-9
        rec=dict(W=W,L=L,U=U,regret=W-U,single=single)
        records[name+'_'+arm]=rec
        rows.extend([[name,arm,j,W[j],L[j],U[j],single[j],int(bad[j])] for j in range(256)])
        out[name+'_'+arm]={k:float(v.mean()) for k,v in rec.items()}|dict(gap=float((U-L).max()),fail=int(bad.sum()))
    def diff(x):
        a,b=records[name+'_'+x+'0'],records[name+'_'+x+'1']
        return {k:a[k]-b[k] for k in a}|dict(floor_minus_F=a['L']-b['W'])
    a,b=diff('S'),diff('H')
    out[name]={k:{t:interval(v,ix) for t,v in dct.items()} for k,dct in [('S',a),('H',b),('I',{q:a[q]-b[q] for q in a})]}
    print(name,out[name]['S']['floor_minus_F'],out[name]['I']['U'],out[name]['I']['regret'],flush=True)
write(d/'summary.json',out)
with (d/'tasks.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['controller','arm','task','W','L','U','best_chain','fail'])
    w.writerows(rows)
write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha={p.name:sha(p) for p in d.iterdir()}))
print(verify(d))
