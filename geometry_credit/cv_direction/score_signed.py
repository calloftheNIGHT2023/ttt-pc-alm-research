"""Standalone audit. No training framework or solver import."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,hashlib,csv,sys
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('SIGNED_ROOT',HERE.parents[1]/'results'/'cv_direction_20261218'))
SEEDS=[1218401,1218402]
GEOS=['raw','white']
ARMS=['Full','Reset','Zero','Direct']
def get(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def files(d):return {p.name:sha(p) for p in d.iterdir() if p.is_file() and p.name!='manifest.json'}
def verify(d):
    assert files(d)==get(d/'manifest.json')['sha'],d
    return sha(d/'manifest.json')
def write(f,v):
    with f.open('x') as out:json.dump(v,out,allow_nan=False,indent=1)
def check_direct(z,key,i):
    v=z[key+'_phi']
    arm=key.split('_')[1]
    X,Q,w,t=z['K'][i],z['Q'][i],z['W'][i,:,:3],z['y'][i,:,None]
    G=X.T@X
    sc=G.trace()/64
    mu,p=np.exp(v[:2])*sc
    ell,lo,hi=expit(v[2:5])
    b=v[5]*t.mean()
    h=0.;prev=1.
    for j,(base,d,f) in enumerate(z[key+'_table']):
        s=X@w+b
        r=((s-t)**2).mean(0)+1e-6
        u=base+d*np.log(r)+f*np.log(r/prev)
        prev=r
        if arm=='Direct':
            eta=expit(v[3]+v[4]*j/99)
            u+=(v[2]-np.log(4.))*np.maximum(1-t*s,0).mean(0)
            rhs=X.T@(t-b)
        else:
            eta=float(arm!='Zero')
            a=s-int(arm=='Full')*h
            kap=np.where(t*a<1,lo,hi)
            act=(1-kap)*a+kap*t
            h=ell*(act-a)
            rhs=X.T@(act+h-b)
        gam=sc*np.exp(np.clip(u,-16,5))
        tmp=rhs+(p+eta*gam)*w
        w=np.stack([np.linalg.solve(G+np.eye(64)*(mu+p+g),col) for col,g in zip(tmp.T,gam)],1)
    return float(abs(np.exp(v[6])*(Q@w+b)-z[key+'_chain'][i,:,:3]).max())
def verify_loo(z,i):
    X,Q,y=z['K'][i],z['Q'][i],z['y'][i]
    L=np.linalg.eigvalsh(X.T@X)
    lambdas=[1.]+[L.mean()*10**(i/2) for i in range(-8,9)]
    scores=[]
    for l in lambdas:
        pred=[]
        for j in range(len(X)):
            a=np.delete(X,j,axis=0)
            b=np.delete(y,j)
            x=a-a.mean(0)
            w=np.linalg.solve(x.T@x+np.eye(64)*l,x.T@(b-b.mean()))
            pred.append((X[j]-a.mean(0))@w+b.mean())
        scores.append(np.mean((np.array(pred)-y)**2))
    l=lambdas[int(np.argmin(scores))]
    pred=Q@np.linalg.solve(X.T@X+l*np.eye(64),X.T@(y-y.mean()))+y.mean()
    return float(abs(pred-z['loo'][i]).max())
def stats(rows):
    rng=np.random.default_rng(1218431)
    ix=np.hstack([rng.integers(i,i+128,(5000,128)) for i in (0,128)])
    def compare(p,q):
        diff=p-q
        lo,hi=np.percentile(diff[ix].mean(1),[2.5,97.5])
        return [float(diff.mean()),float(lo),float(hi)]
    ret={}
    for geo in GEOS:
        for seed in SEEDS:
            f=f'{geo}_Full_{seed}';r=f'{geo}_Reset_{seed}'
            other=[geo+'_'+n for n in ['closed','ridge1','loo']]+[f'{geo}_{m}_{seed}' for m in ['Direct','Reset','Zero']]
            other+=[f+'_'+k for k in ['fixed','exact','swap','path']]+[f'old{geo}_Full_{seed-100}']
            ret[f]={n:compare(rows[f],rows[n]) for n in other}
            for n in ['_swap','_path']:ret[f][r+n]=compare(rows[r+n],rows[r])
    return ret
def main():
    lock=get(ROOT/'lock'/'lock.json')
    hashes={'lock':verify(ROOT/'lock'),'preflight':verify(ROOT/'preflight')}
    for name,v in lock['code'].items():assert sha(HERE/name)==v
    row={};full_scores={};train={};checks={};timing={};paired={};extra={};image_ids=None;sup=None;target=None;init=None
    for geo in GEOS:
        pr=ROOT/('test_'+geo)
        hashes['test_'+geo]=verify(pr)
        assert get(pr/'open.json')['lock']==sha(ROOT/'lock'/'lock.json')
        times=get(pr/'timing.json')
        timing[geo]={k:sum(v)*1000/256 for k,v in times.items()}
        z=dict(np.load(pr/'pred.npz'))
        Y=np.load(pr/'answers.npy')
        assert set(np.unique(Y))=={-1.,1.} and set(np.unique(z['y']))=={-1.,1.}
        if image_ids is None:image_ids,sup,target,init=z['ids'],z['y'],Y,z['W']
        assert all(np.array_equal(a,b) for a,b in [(image_ids,z['ids']),(sup,z['y']),(target,Y),(init,z['W'])])
        assert all(len(set(ids))==192 for ids in z['ids'])
        def record(key,p):
            assert np.isfinite(p).all()
            hits=(p>=0)==(Y>0)
            row[key]=hits.mean(1)
            full_scores[key]=hits
        for n in ['closed','ridge1','loo']:record(geo+'_'+n,z[n])
        tag=lock['closed'][geo]['choice']
        coeff,mult=tag.split('_')
        with np.load(ROOT/'lock'/'closed.npz') as grid:
            scores=grid[geo].mean(0)
            assert len(scores)==108 and scores.max()==scores[lock['closed'][geo]['index']]
        K=z['K'];Q=z['Q'];y=z['y']
        G=K.transpose(0,2,1)@K
        I=np.eye(64)[None]
        for n in ['closed','ridge1']:
            lam=1. if coeff=='abs1' or n=='ridge1' else G.trace(axis1=1,axis2=2)[:,None,None]/64*10**(int(coeff)/2)
            b=1. if n=='ridge1' else float(mult)
            ym=y.mean(1,keepdims=True)
            pred=(Q@np.linalg.solve(G+lam*I,K.transpose(0,2,1)@(y-ym)[:,:,None]))[:,:,0]+b*ym
            np.testing.assert_allclose(pred,z[n],atol=1e-9)
        checks[geo+'loo']=verify_loo(z,0)
        assert checks[geo+'loo']<1e-8
        for seed in SEEDS:
            k=f'old{geo}_Full_{seed-100}'
            record(k,z[k])
        for arm in ARMS:
            name=geo+'_'+arm
            tr=ROOT/name;vd=ROOT/('valid_'+name)
            hashes[name]=verify(tr)
            hashes['valid_'+name]=verify(vd)
            assert hashes['valid_'+name]==lock['sources'][name]
            assert hashes[name]==get(vd/'freeze.json')['train']
            history=[json.loads(t) for t in (tr/'steps.jsonl').read_bytes().splitlines()]
            failures=get(tr/'failures.json')
            for r0 in history:
                j=(r0['seed'],r0['step'])
                assert paired.setdefault(j,r0['input_hash'])==r0['input_hash']
                np.testing.assert_allclose(np.hypot(r0['table'],np.linalg.norm(r0['phi'])),r0['grad'],rtol=5.e-6)
            for seed in SEEDS:
                key=f'{name}_{seed}'
                info=lock['picks'][key]
                assert info['hash']==sha(tr/info['file'])
                with np.load(vd/'scores.npz') as scores:
                    val={file:scores[file].mean(0) for file in info['all']}
                    for file,x in val.items():np.testing.assert_allclose(x,info['all'][file])
                    assert min(val,key=lambda n:(-val[n][0],val[n][1]))==info['file']
                hist=[a for a in history if a['seed']==seed]
                grad=np.array([a['grad'] for a in hist])
                assert len(grad)==384 or failures
                train[key]=dict(n=len(grad),over=int((grad>1).sum()),p95=float(np.quantile(grad,.95)),maximum=float(grad.max()),
                    seconds=sum(a['seconds'] for a in hist),file=info['file'],failures=failures)
                v=z[key+'_phi']
                raw=z[key+'_chain']
                wt=softmax(-np.exp(v[7])*z[key+'_rss'],axis=1)
                np.testing.assert_allclose(wt,z[key+'_weights'],atol=1e-10)
                p=(raw*wt[:,None]).sum(2)
                np.testing.assert_allclose(p,z[key],atol=1e-9)
                record(key,p)
                checks[key]=[check_direct(z,key,i) for i in (0,128)]
                aux=dict(phi=v.tolist(),median_std=float(np.median(raw.std(2))),max_std=float(raw.std(2).max()),
                        laststep=float(np.median(z[key+'_delta'])),ess=float((1/(wt**2).sum(1)).mean()))
                if arm in ('Full','Reset'):
                    aux['median_gap']=float(np.median(z[key+'_gap']))
                    for s in ['_swap','_path']:record(key+s,z[key+s])
                if arm=='Full':
                    for s in ['_fixed','_exact']:
                        record(key+s,z[key+s])
                        aux[s]=dict(flips=int((full_scores[key]!=full_scores[key+s]).sum()),max_abs_logit=float(abs(z[key+s]-z[key]).max()))
                    aux['max_stationarity']=float(z[key+'_check'][:,1].max())
                    aux['failed_stationarity']=int((z[key+'_check'][:,1]>1e-7).sum())
                    aux['max_steps']=float(z[key+'_check'][:,0].max())
                extra[key]=aux
    diffs=stats(row)
    for key,tt in diffs.items():
        f=full_scores[key];extra[key]['changes']={}
        for name in tt:
            r=full_scores[name]
            src,dst=(full_scores[name.rsplit('_',1)[0]],r) if ('_Reset_' in name and name.endswith(('_swap','_path'))) else (r,f)
            extra[key]['changes'][name]=[int((~src&dst).sum()),int((src&~dst).sum())]
    dest=ROOT/'audit'
    dest.mkdir(exist_ok=False)
    with (dest/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['model','task','accuracy'])
        for k,a in row.items():w.writerows((k,i,v) for i,v in enumerate(a))
    write(dest/'summary.json',dict(hashes=hashes,unique_train=len(paired),images=len(np.unique(image_ids)),nqueries=Y.size,
        means={k:float(v.mean()) for k,v in row.items()},comparisons=diffs,train=train,ms=timing,diagnostics=extra,checks=checks))
    write(dest/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(dest)))
    print('PASS',verify(dest))
    for name,a in row.items():print(name,round(float(a.mean()),6))
if __name__=='__main__':main()
