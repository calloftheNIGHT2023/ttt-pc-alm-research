from audit_ret import *
from scipy.linalg import qr,solve_triangular,svdvals
OUT=Path(os.environ['ODDS_ROOT'])
def probe():
    from common_ret import features,ROOT as parent,BACK
    d=OUT/'images_rank'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha={k:sha(HERE/k) for k in ['REAL_PROBE.md','real_probe.py']},
                         scores=verify(OUT/'audit'),cache=sha(BACK/'features'/'manifest.json')))
    sel=get(OUT/'lock'/'selection.json')
    rec=get(OUT/'audit'/'summary.json')
    for k in ['test_Full','lock','queries']:assert verify(OUT/k)==rec['sha'][k]
    bank=features('train')['raw'][:768].numpy()
    images=features('test')['raw'].numpy()
    z=dict(np.load(OUT/'queries'/'input.npz'))
    p=dict(np.load(OUT/'test_Full'/'pred.npz'))
    store={};rows=[]
    for seed in SEEDS:
        name=f'Full_{seed}'
        v=sel['models'][name+'_cred']
        tau=np.exp(np.clip(v[2],np.log(.1),np.log(64)))
        u=p['saved_'+name+'_cred']
        scores=[]
        for i,(K,Q,y) in enumerate(zip(z['K'],z['Q'],z['y'])):
            ids=z['ids'][i]
            b=images[ids[:128]].mean(0)
            np.testing.assert_allclose(images[ids]-b,np.vstack([K,Q]),atol=1.e-12)
            x=np.vstack([bank-b,Q])
            E=np.exp(tau*(cos(x,K)-1))
            A=E/E.sum(1,keepdims=True)
            # A @ 1 = 1. Omitting the duplicate intercept preserves the exact span.
            M=np.column_stack((x,A,E))
            w=np.exp(np.clip(v[3],-4,4)*u[i]*y)
            def L(a):return np.exp(v[1])*np.log(((E@((y>0)*a))+1e-8*np.exp(-tau))/((E@((y<0)*a))+1e-8*np.exp(-tau)))
            target=L(w)-L(np.ones_like(w))
            np.testing.assert_allclose(target[768:],p[name+'_cred'][i]-p[name+'_nobeta'][i],atol=1e-10)
            # Economy QR then SVD of the triangular factor, with a rank check.
            T,R=qr(M[:768],mode='economic')
            s=svdvals(R)
            assert s[-1]>1.e-11*s[0]
            coef=solve_triangular(R,T.T@target[:768])
            diff=target-M@coef
            scores.append(p[name+'_nobeta'][i]+M[768:]@coef)
            R2=np.vstack([R,M[768:]])
            rhs=np.concatenate([T.T@target[:768],target[768:]])
            sol,_,rank,_=np.linalg.lstsq(R2,rhs,rcond=1.e-11)
            joint=target-M@sol
            rows.append([name,i,rank,s[-1],s[0]/s[-1],np.linalg.norm(M.T@joint),np.sqrt(np.mean(diff[:768]**2)),
                         np.sqrt(np.mean(diff[768:]**2)),np.sqrt(np.mean(joint**2)),np.sqrt(np.mean(target**2))])
            if i%64==63:print(seed,i+1,flush=True)
        store[name]=np.stack(scores)
    with (d/'cert.csv').open('x',newline='') as f:
        h=csv.writer(f);h.writerow(['model','task','rank','smin','cond','normal','train','query','joint','signal']);h.writerows(rows)
    np.savez(d/'proj.npz',**store)
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    verify(d)
def score():
    a=OUT/'images_rank'
    digest=verify(a)
    assert get(a/'freeze.json')['scores']==verify(OUT/'audit')
    Y=np.load(OUT/'queries'/'answers.npy')
    rng=np.random.default_rng(1218631)
    ix=np.hstack([rng.integers(i,i+128,(5000,128)) for i in (0,128)])
    details={};rows=[]
    with (a/'cert.csv').open() as f:records=list(csv.DictReader(f))
    with np.load(a/'proj.npz') as z,np.load(OUT/'test_Full'/'pred.npz') as full:
        for k in z.files:
            p=full[k+'_cred'];q=z[k]
            detail=summarize(p,q,Y,ix)
            detail['cert']={n:[float(fn([float(r[n]) for r in records if r['model']==k])) for fn in [np.min,np.median,np.max]] for n in list(records[0])[2:]}
            detail['acc']=float(((q>=0)==(Y>0)).mean())
            detail['loss_proj']=float(np.logaddexp(0,-Y*q).mean())
            details[k]=detail
            print(k,detail)
            for i in range(256):rows.append([k,i,((q[i]>=0)==(Y[i]>0)).mean(),np.logaddexp(0,-Y[i]*q[i]).mean()])
    d=OUT/'image_audit'
    d.mkdir(exist_ok=False)
    write(d/'summary.json',dict(images=digest,details=details))
    with (d/'tasks.csv').open('x',newline='') as f:
        h=csv.writer(f);h.writerow(['model','task','accuracy','loss']);h.writerows(rows)
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    print('PASS',verify(d))
if __name__=='__main__':{'probe':probe,'score':score}[sys.argv[1]]()
