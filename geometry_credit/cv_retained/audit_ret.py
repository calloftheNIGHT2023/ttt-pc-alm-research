"""NumPy replay, support only certificate and paired scoring. No torch import."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import math,json,hashlib,csv,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RETAINED_ROOT',HERE.parents[1]/'results'/'cv_retained_20261218'))
ARMS=['Full','Reset','Observer','Direct','Linear','Closed','ClosedRead','Weighted','Kernel']
SEEDS=[1218501,1218502]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def write(f,obj):
    with f.open('x') as z:json.dump(obj,z,indent=1,allow_nan=False)
def files(d):return {p.name:sha(p) for p in d.iterdir() if p.is_file() and p.name!='manifest.json'}
def verify(d):
    assert files(d)==get(d/'manifest.json')['sha'],d
    return sha(d/'manifest.json')
def cos(q,x):return (q/np.linalg.norm(q,axis=-1,keepdims=True))@(x/np.linalg.norm(x,axis=-1,keepdims=True)).swapaxes(-1,-2)
def replay(z,p,key,i,mode='native'):
    X,Q,y,W=[z[k][i] for k in ['K','Q','y','w']]
    arm=key.split('_')[0]
    if mode=='reset':arm='Reset'
    v,r,t,c,wt,mix=[p[key+'_'+k] for k in ['v','read','table','ctrl','wgt','mix']]
    b=v[5]*y.mean()
    y=y[:,None]
    g=np.exp(v[6])
    tau=np.exp(np.clip(r[0],-3,5))
    I=np.eye(64)
    G=X.T@X
    scale=G.trace()/64
    mu,prox=scale*np.exp(v[:2])
    if arm=='Kernel':
        u=expit(mix[0])
        def kernel(x):return u*np.exp(tau*(cos(x,X)-1))+(1-u)*(x@X.T)/(G.trace()/128)
        a=np.linalg.solve(kernel(X)+np.exp(v[0])*np.eye(128),y-b)
        return g*(kernel(Q)@a+b)[:,0]
    closed=arm in ['Closed','ClosedRead','Weighted']
    direct=arm in ['Observer','Direct','Linear']
    ell,low,high=expit(v[2:5])
    L,V=np.linalg.eigh(G)
    h=0.;prev=1.
    if closed:
        D=np.ones_like(y)
        if arm=='Weighted':
            s=wt[0]*y*(X@W.mean(1,keepdims=True)+b)+wt[1]*((X**2).sum(1,keepdims=True)/(G.trace()/128)-1)+wt[2]*(cos(X,X)@y)*y/8
            D=np.exp(np.clip(s,-4,4));D/=D.mean()
        sol=np.linalg.solve(X.T@(X*D)+mu*I,X.T@(D*(y-b)))
        if arm=='Closed':return g*(Q@sol+b)[:,0]
    saved=[]
    for j,(a,d,f) in enumerate(t):
        s=X@W+b
        adj=s if arm=='Reset' else s-h
        dx=np.where(y*adj<1,low,high)*(y-adj)
        h=ell*dx
        if j+1 in (2,4,8,16):saved.append(h*(1-ell*low)/(ell*low))
        if closed:
            W=np.repeat(sol,32,axis=1)
            if j>=15:break
            continue
        e=((s-y)**2).mean(0)+1e-6
        u=a+d*np.log(e)+f*np.log(e/prev)
        prev=e
        eta=1.
        if direct:
            eta=expit(c[1]+c[2]*j/99)
            u+=c[0]*np.maximum(1-y*s,0).mean(0)
        gamma=scale*np.exp(np.clip(u,-16,5))
        target=y if direct or mode=='off' else adj+(1+ell)*dx
        rhs=X.T@(target-b)+(prox+eta*gamma)*W
        W=V@((V.T@rhs)/(L[:,None]+mu+prox+gamma))
    residual=y-X@W-b
    weight=softmax(-np.exp(v[7])*(residual**2).mean(0))
    lin=g*(Q@W@weight+b)
    if arm=='Linear':return lin
    a=r[1]*y[:,0]+r[2]*(residual@weight)
    if arm!='Direct':
        a+=r[3]*sum(vv*(hh@weight) for vv,hh in zip(softmax(r[4:]),saved))
    return lin+softmax(tau*cos(Q,X),axis=1)@a
def sample():
    rng=np.random.default_rng(1218531)
    return np.hstack([rng.integers(i,i+128,(5000,128)) for i in [0,128]])
def ci(delta,ix):
    return [float(delta.mean()),*np.percentile(delta[ix].mean(1),[2.5,97.5]).tolist()]
def project(X,y,v):
    H=np.column_stack((np.ones(len(X)),y,X))
    return v-H@np.linalg.lstsq(H,v,rcond=1e-10)[0]
def certificate(z,p,k):
    K,Q,y=z['K'],z['Q'],z['y']
    v=p[k+'_credit'][:,:,0]
    Z=np.concatenate([K,Q],1)
    A=softmax(p[k+'_tau'][:,None,None]*cos(Z,K),axis=2)
    extras=[];rows=[]
    for i in range(len(K)):
        B=np.column_stack((np.ones(128),y[i],K[i]))
        H=np.column_stack((np.ones(192),Z[i],A[i]@B))
        x=A[i]@v[i]
        comp=project(K[i],y[i],v[i])
        np.testing.assert_allclose(comp,p[k+'_orth'][i,:,0],atol=2e-9)
        extras.append(A[i,128:]@comp)
        coef,_,rank,_=np.linalg.lstsq(H,x,rcond=1e-12)
        norm=np.linalg.norm(x-H@coef)
        rows.append([rank,norm/np.sqrt(192),norm/max(np.linalg.norm(x),1e-30),np.linalg.norm(comp)/max(np.linalg.norm(v[i]),1.e-30)])
    np.testing.assert_allclose(p[k]-np.array(extras),p[k+'_noproj'],atol=1e-9)
    np.testing.assert_allclose(p[k+'_nohist']+(A[:,128:]@v[:,:,None])[:,:,0],p[k],atol=1e-9)
    rows=np.array(rows)
    return rows,dict(n=int((rows[:,1]>1.e-7).sum()),median=np.median(rows,axis=0).tolist(),min_rms=float(rows[:,1].min()))
def summarize(main,base,Y,ix):
    ref=(base>=0)==(Y>0)
    act=(main>=0)==(Y>0)
    da=act.astype(float)-ref.astype(float)
    dl=np.logaddexp(0,-Y*main)-np.logaddexp(0,-Y*base)
    d=main-base
    align=((Y>0)-expit(base))*d
    penalty=d*d/8
    bound=penalty-align
    assert np.max(dl-bound)<1e-10
    return dict(delta=ci(da.mean(1),ix),loss=ci(dl.mean(1),ix),alignment=float(align.mean()),
            cost=float(penalty.mean()),bound=ci(bound.mean(1),ix),rms=float(np.sqrt((d*d).mean())),
            fixed=int((da>0).sum()),broken=int((da<0).sum()))
def main():
    hashes={k:verify(ROOT/k) for k in ['preflight','lock','queries']}
    sel=get(ROOT/'lock'/'selection.json')
    for k,h in sel['sha'].items():assert sha(HERE/k)==h
    opened=get(ROOT/'queries'/'open.json')
    assert sel['utc']<opened['utc'] and opened['lock']==sha(ROOT/'lock'/'selection.json')
    z=dict(np.load(ROOT/'queries'/'input.npz'))
    assert all(len(np.unique(ids))==192 for ids in z['ids'])
    assert z['K'].shape==(256,128,64) and z['w'].shape==(256,64,32)
    train={};pair={};scores={};time={};cert={};certrows=[];err={}
    for arm in ARMS:
        tr=ROOT/arm;te=ROOT/('test_'+arm);va=ROOT/('valid_'+arm)
        for d in [tr,te,va]:hashes[d.name]=verify(d)
        assert sel['sources'][arm]==[hashes[tr.name],hashes[va.name]]
        assert get(te/'freeze.json')['inputs']==hashes['queries']
        assert not get(tr/'failures.json')
        hist=[json.loads(x) for x in (tr/'steps.jsonl').read_bytes().splitlines()]
        for h in hist:
            j=h['seed'],h['step']
            assert pair.setdefault(j,h['input_hash'])==h['input_hash']
            assert abs(math.hypot(*h['norms'].values())-h['grad'])<1e-9
        p=dict(np.load(te/'pred.npz'))
        for seed in SEEDS:
            k=f'{arm}_{seed}'
            item=sel['models'][k]
            assert sha(tr/item['file'])==item['sha']
            with np.load(va/'scores.npz') as sc:
                choices={name:sc[name].mean(0) for name in item['all']}
                assert min(choices,key=lambda n:(-choices[n][0],choices[n][1]))==item['file']
            batch=[a for a in hist if a['seed']==seed]
            grad=np.array([x['grad'] for x in batch])
            assert len(grad)==(384 if arm in ARMS[:5] else 192)
            train[k]=dict(n=len(grad),maximum=float(grad.max()),over=int((grad>1).sum()),seconds=sum(r['seconds'] for r in batch),
                        selected=item['file'],parameters=get(tr/'freeze.json')['active'],read=p[k+'_read'].tolist(),v=p[k+'_v'].tolist())
            time[k]=sum(get(te/'timing.json')[k])/256*1000
            scores[k]=p[k]
            err[k]=max(float(np.abs(replay(z,p,k,i)-p[k][i]).max()) for i in [0,128])
            if arm=='Full':
                for mode in ['off','reset']:
                    err[k+'_'+mode]=max(float(np.abs(replay(z,p,k,i,mode)-p[k+'_'+mode][i]).max()) for i in [0,128])
                for suffix in ['linear','nohist','noproj','reset','off']:scores[k+'_'+suffix]=p[k+'_'+suffix]
                a,cert[k]=certificate(z,p,k)
                certrows.extend([[k,i,*row] for i,row in enumerate(a)])
        print(arm,'checked',flush=True)
    assert max(err.values())<1e-8,err
    Y=np.load(ROOT/'queries'/'answers.npy')
    assert Y.shape==(256,64) and set(np.unique(Y))=={-1.,1.}
    ix=sample()
    means={};details={};rows=[]
    for k,p in scores.items():
        a=((p>=0)==(Y>0)).mean(1)
        l=np.logaddexp(0,-Y*p).mean(1)
        means[k]=[float(a.mean()),float(l.mean())]
        rows.extend([[k,i,ai,li] for i,(ai,li) in enumerate(zip(a,l))])
    for seed in SEEDS:
        k=f'Full_{seed}'
        details[k]={n:summarize(scores[k],p,Y,ix) for n,p in scores.items() if n!=k and str(seed) in n}
    d=ROOT/'audit'
    d.mkdir(exist_ok=False)
    for name,header,values in [('tasks',['model','task','accuracy','loss'],rows),('certificate',['model','task','rank','rms','relative','support_ratio'],certrows)]:
        with (d/(name+'.csv')).open('x',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(values)
    write(d/'summary.json',dict(sha=hashes,train=train,images=len(np.unique(z['ids'])),unique_train=len(pair),errors=err,ms=time,cert=cert,means=means,comparisons=details))
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    print('PASS',verify(d))
if __name__=='__main__':main()
