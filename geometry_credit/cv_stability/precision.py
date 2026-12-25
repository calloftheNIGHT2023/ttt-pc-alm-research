"""Post hoc score-sensitivity check after the direct replay discrepancy. No model selection."""
from score import *
src=Path(sys.argv[1])
verify(src/'audit')
p=src/'prediction'
mh=verify(p)
d=src/'sensitivity'
d.mkdir(exist_ok=False)
write(d/'freeze.json',dict(utc=now(),code=sha(Path(__file__)),source=mh,
    scope='All 256 tasks and all 32 chains. Compare NumPy SVD with spectral predictions on old and anchored Full, fixed choices. Resample by unique image for closest comparison and matched arm.'))
X=dict(np.load(p/'inputs.npz'))
Y=np.load(p/'answers.npy')
def score(z,Y):
    return np.mean((z-Y)**2,1)/np.var(Y,axis=1,ddof=1)
rank={}
checks={}
errs={}
# Rebuild support computation by independent SVD with an analytic expression for the soft activity.
def replay(model,anchor):
    mu,c,g,prox,sr,gain,_,temp=np.exp(model['phi'])
    diffs=[];raw_diff=[]; values=[]
    for i in range(0,256,8):
        sl=slice(i,i+8)
        K,Q,y,w=[X[k][sl] for k in ('K','Q','y','W')]
        U,L,V=np.linalg.svd(K,full_matrices=False)
        w=V@w
        K=U*L[:,None,:]
        Q=Q@V.transpose(0,2,1)
        L=L[:,:,None]**2
        scale=L.mean(1,keepdims=True)
        y=y[:,:,None]
        prev=power=(y*y).mean(1,keepdims=True)+1.e-6
        h=0.
        for b,dd,f in model['table']:
            z=K@w
            r=((abs(z)-y)**2).mean(1,keepdims=True)
            gamma=scale*np.exp((b+dd*np.log((r+1.e-6)/power)+f*np.log((r+1.e-6)/prev)).clip(-16,5))
            prev=r+1.e-6
            a=z-h
            tau=c*r+1.e-6
            u=abs(a)
            s=np.where(u<=2*y,(a+2*y*np.tanh(2*y*a/(3*tau)))/3,
                       np.sign(a)*(2*y+u)/3*expit((2*y+u)**2/(6*tau)))
            if anchor:s=np.sign(s)*np.minimum(abs(s),np.maximum(2,8*r/power)*u)
            h=(s-a)/(1+g*r)
            w=(K.transpose(0,2,1)@(s+h)+(prox*scale+int(anchor)*gamma)*w)/(L+mu+gamma+prox*scale)
        r=((abs(K@w)-y)**2).mean(1,keepdims=True)
        m=Q@w
        sd=np.sqrt(sr*r+1e-6)
        raw=gain*(sd*np.sqrt(2/np.pi)*np.exp(-.5*(m/sd)**2)+m*erf(m/(np.sqrt(2)*sd)))+model['phi'][6]
        mix=softmax(-temp*r/r.min(2,keepdims=True),axis=2)
        pred=np.sum(raw*mix,2)
        values.extend(score(pred,Y[sl]))
        diffs.extend(abs(pred-model['pred'][sl]).max(1))
        raw_diff.extend(abs(raw-model['raw'][sl]).max((1,2)))
    delta=np.asarray(values)-score(model['pred'],Y)
    return dict(raw_max=float(np.max(raw_diff)),raw_gt1e_4=int(np.sum(np.array(raw_diff)>1e-4)),
        mix_max=float(np.max(diffs)),nmse_delta=float(delta.mean()),nmse_max=float(abs(delta).max()),
        nmse_alternative=float(np.mean(values)),absolute_nmse_delta=float(np.abs(delta).mean()),spot=[float(raw_diff[j]) for j in [0,128]])
for mid in get(src/'validation'/'lock.json')['models']:
    with np.load(p/(mid+'.npz')) as m:
        errs[mid]=score(m['pred'],Y)
        if mid.endswith('_Full') and ('_anchor_' in mid or '_native_' in mid):
            checks[mid]=replay(m,'_anchor_' in mid)
            print(mid,checks[mid],flush=True)
ids,rev=np.unique(X['ids'],return_inverse=True)
rng=np.random.default_rng(1218231)
ix=rng.integers(len(ids),size=(5000,len(ids)))
weight=np.bincount(rev)[ix].sum(1)
for key in checks:
    if 'anchor' not in key:continue
    for method in ['native_Reset','clip1_Reset','free_Reset','anchor_Reset','native_Full']:
        delta=errs[key[:8]+method]-errs[key]
        vals=np.bincount(rev,weights=delta)[ix].sum(1)/weight
        rank[key+'_'+method]=np.quantile(vals,[.025,.975]).tolist()
write(d/'summary.json',dict(svd=checks,cluster=rank))
print(seal(d))
