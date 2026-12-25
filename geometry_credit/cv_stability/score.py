"""Independent scoring and linear-system replay, no import from solver or torch."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import csv,sys,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.special import softmax,erf,expit
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'results'/'cv_e2e_20261218'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def log(p):return [json.loads(t) for t in p.read_bytes().splitlines()]
def now():return datetime.now(timezone.utc).isoformat()
def write(p,r):
    with p.open('x') as f:json.dump(r,f,indent=1,allow_nan=False)
def files(p):return {f.name:sha(f) for f in p.iterdir() if f.is_file() and f.name!='manifest.json'}
def verify(p):
    assert files(p)==get(p/'manifest.json')['sha'],p
    return sha(p/'manifest.json')
def seal(p):
    write(p/'manifest.json',dict(utc=now(),sha=files(p)))
    return verify(p)
def direct(data,m,i,keep,bounded,anchor):
    K,Q,y,w=[data[k][i] for k in ['K','Q','y','W']]
    w=w[:,:3].copy()
    y=y[:,None]
    h=np.zeros((128,3))
    mu,c,g,prox,sr,gain,_,temp=np.exp(m['phi'])
    G=K.T@K
    sc=G.trace()/64
    p=prox*sc
    prev=power=np.mean(y*y)+1e-6
    for b,d,f in m['table']:
        z=K@w
        r=np.mean((np.abs(z)-y)**2,axis=0)
        a=z-keep*h
        logits=b+d*np.log((r+1e-6)/power)+f*np.log((r+1e-6)/prev)
        beta=mu+sc*np.exp(logits.clip(-16,5))
        prev=r+1e-6
        # Unclipped candidates have a closed form. For the exterior only the nonzero candidate contributes.
        u=np.abs(a)
        tau=c*r+1e-6
        s=np.where(u<=2*y,(a+2*y*np.tanh(2*y*a/(3*tau)))/3,
                   np.sign(a)*(2*y+u)/3*expit((2*y+u)**2/(6*tau)))
        if bounded:s=np.sign(s)*np.minimum(np.abs(s),np.maximum(2,8*r/power)*u)
        h=(s-a)/(1+g*r)
        rhs=K.T@(s+h)+(p+anchor*(beta-mu))*w
        w=np.stack([np.linalg.solve(G+np.eye(64)*(p+v),target) for v,target in zip(beta,rhs.T)],axis=1)
    rss=np.mean((abs(K@w)-y)**2,axis=0)
    mQ=Q@w
    sd=np.sqrt(sr*rss+1e-6)
    raw=gain*(sd*np.sqrt(2/np.pi)*np.exp(-.5*(mQ/sd)**2)+mQ*erf(mQ/(np.sqrt(2)*sd)))+m['phi'][6]
    return [float(np.max(abs(raw-m['raw'][i,:,:3]))),float(np.max(abs(rss-m['rss'][i,:3])))]
def summarize_train(src):
    r=log(src/'train'/'train.jsonl')
    hist=log(BASE/'training'/'steps.jsonl')
    for v in hist:v.update(method=v['mode'],arm='native')
    rows=hist+r
    fails=get(src/'train'/'failures.json')
    for seed in [1218101,1218102]:
        rows.extend(log(src/f'anchor{seed}'/'train.jsonl'))
        fails.extend(get(src/f'anchor{seed}'/'failures.json'))
    def stats(z):
        g=np.array([u['grad'] for u in z])
        return dict(steps=len(g),gt1=int((g>1).sum()),frac=float((g>1).mean()),q50=float(np.median(g)),
              q95=float(np.quantile(g,.95)),q99=float(np.quantile(g,.99)),maximum=float(g.max()),
              nmse=float(np.mean([u['nmse'] for u in z])),seconds=sum(u['wall'] for u in z))
    table={}
    for seed in [1218101,1218102]:
        for cond in ['native','clip1','free','anchor']:
            for method in ['Full','Reset']:
                mid=f'{seed}_{cond}_{method}'
                sel=[u for u in rows if (u['seed'],u['arm'],u['method'])==(seed,cond,method)]
                if not sel:continue
                table[mid]=dict(pooled=stats(sel))
                for init in ['flat','pulse']:
                    group=[u for u in sel if u['init']==init]
                    missing=[f for f in fails if f['key']==mid+'_'+init]
                    expected=missing[0]['step']-1 if missing else 192
                    assert [u['step'] for u in group]==list(range(1,expected+1))
                    if group:table[mid][init]=stats(group)
                    if cond!='native':
                        for u in group:
                            np.testing.assert_allclose(u['grad'],np.hypot(np.linalg.norm(u['phi']),u['schedule']),rtol=3e-6)
    return table
def stats(E):
    rng=np.random.default_rng(1218231)
    ix=np.hstack([rng.integers(start,start+128,size=(5000,128)) for start in (0,128)])
    def ci(a):
        lo,hi=np.quantile(a[ix].mean(1),[.025,.975])
        return [float(a.mean()),float(lo),float(hi)]
    comparisons={}
    for seed in [1218101,1218102]:
        for c in ['clip1','free','anchor']:
            mid=f'{seed}_{c}_Full'
            F=E[mid]
            comparisons[mid]={b:ci(E[f'{seed}_{b}_Reset']-F) for b in ['native','clip1','free','anchor']}
            comparisons[mid]['new_minus_old']=ci(F-E[f'{seed}_native_Full'])
    return comparisons
def main(src):
    manifests={k:verify(src/k) for k in ['diagnostic','screen','train','validation','prediction']}
    vd=src/'validation'
    lock=get(vd/'lock.json')
    for seed,h in lock['anchor'].items():
        manifests['anchor'+seed]=verify(src/('anchor'+seed))
        assert manifests['anchor'+seed]==h
    pr=src/'prediction'
    assert lock['old']==verify(BASE/'training') and lock['train']==manifests['train']
    assert sha(vd/'lock.json')==get(pr/'open.json')['lock']
    for name,hashcode in lock['sha'].items():assert sha(HERE/name)==hashcode
    with np.load(vd/'validation.npz') as valid:
        for k,info in lock['models'].items():
            for n,v in info['means'].items():np.testing.assert_allclose(v,valid[n].mean(),rtol=1e-12)
            assert info['file']==min(info['means'],key=info['means'].get)
            path=BASE/'training' if '_native_' in k else (src/('anchor'+k[:7]) if '_anchor_' in k else src/'train')
            assert sha(path/info['file'])==info['sha']
    Y=np.load(pr/'answers.npy')
    assert Y.shape==(256,64)
    data=dict(np.load(pr/'inputs.npz'))
    den=Y.var(1,ddof=1).clip(min=1e-8)
    wall=get(pr/'seconds.json')
    E={}; diagnostics={}; entries=[]
    for mid in lock['models']:
        m=dict(np.load(pr/(mid+'.npz')))
        rss=m['rss']
        w=softmax(-np.exp(m['phi'][-1])*(rss/rss.min(1,keepdims=True).clip(min=1e-12)-1),axis=1)
        np.testing.assert_allclose(w,m['weights'],rtol=1e-10,atol=1e-12)
        pred=(m['raw']*w[:,None]).sum(2)
        np.testing.assert_allclose(pred,m['pred'],rtol=1e-10,atol=1e-12)
        E[mid]=np.mean((pred-Y)**2,1)/den
        assert np.isfinite(E[mid]).all()
        entries.extend([mid,i,idx,err] for i,(idx,err) in enumerate(zip(data['ids'],E[mid])))
        chk=[direct(data,m,i,int(mid.endswith('Full')),'_native_' not in mid,int('_anchor_' in mid)) for i in [0,128]]
        diagnostics[mid]=dict(nmse=float(E[mid].mean()),ms_per_task=1000*sum(wall[mid])/256,
            check=chk,temperature=np.exp(m['phi'][1]),leak=np.exp(m['phi'][2]),prox=np.exp(m['phi'][3]))
        print(mid,round(E[mid].mean(),5),'max replay discrepancy',np.max(chk),flush=True)
    test=stats(E)
    train=summarize_train(src)
    d=src/'audit'
    d.mkdir(exist_ok=False)
    with (d/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','task','image','nmse'])
        w.writerows(entries)
    write(d/'summary.json',dict(utc=now(),manifests=manifests,unique=int(np.unique(data['ids']).size),
        train=train,test=diagnostics,comparisons=test,shared_spectral_time=wall['spectral']))
    print('verified',seal(d))
    for k,v in test.items():print(k,v)
if __name__=='__main__':main(Path(sys.argv[1]))
