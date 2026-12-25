"""Standalone NumPy/SciPy audit. Does not import the learning code."""
import os
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import numpy as np
from scipy.special import erf,expit,softmax
import json,hashlib,sys,csv,math
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def write(p,v):
    with p.open('x',encoding='utf8') as f: json.dump(v,f,indent=1,allow_nan=False)
def verify(p):
    m=get(p/'manifest.json')['sha']
    assert m=={q.name:sha(q) for q in p.iterdir() if q.name!='manifest.json' and q.is_file()}
    return sha(p/'manifest.json')
def interval(x,ix):
    lo,hi=np.quantile(x[ix].mean(1),[.025,.975])
    return [float(x.mean()),float(lo),float(hi)]
def wt(r,tmp):
    return softmax(-tmp*(r/r.min(1,keepdims=True).clip(1e-12)-1),axis=1)
def spot(z,s,i,keep):
    # Direct solves without spectral coordinates. The two-step test is the gate.
    K,y,Q,w=[s[k][i] for k in ('K','y','Q','W')]
    w=w[:,:3].copy()
    y=y[:,None]
    mu,c,g,prox,sr,gain,_,tmp=np.exp(z['phi'])
    G=K.T@K
    scale=G.trace()/64
    p=scale*prox
    power=np.mean(y*y)+1.e-6
    prev=power
    h=np.zeros((len(y),3))
    head=[]
    mismatch=[]
    for j,(b,d,f) in enumerate(z['table']):
        m=K@w
        r=np.mean((abs(m)-y)**2,axis=0)
        u=r+1.e-6
        beta=mu+scale*np.exp(np.clip(b+d*np.log(u/power)+f*np.log(u/prev),-16,5))
        prev=u
        mismatch.append(np.max(abs(beta-z['path'][i,j,:3])/(1+beta)))
        def solve_step(flag):
            a=m-flag*h
            pos=np.maximum(0,(a+2*y)/3)
            neg=np.minimum(0,(a-2*y)/3)
            def E(v): return (abs(v)-y)**2+.5*(v-a)**2
            act=neg+expit((E(neg)-E(pos))/(c*r+1e-6))*(pos-neg)
            hn=(flag*h+act-m)/(1+g*r)
            rhs=K.T@(act+hn)+p*w
            wn=np.stack([np.linalg.solve(G+np.eye(64)*(bb+p),t) for bb,t in zip(beta,rhs.T)],1)
            return wn,hn,rhs
        if j==1:
            a,_,t=solve_step(1)
            base,_,v=solve_step(0)
            e=t-v
            frac=(a*e).sum(0)/(a*a).sum(0)
            for key,coeff in [('transverse',frac),('bounded',np.minimum(frac,beta))]:
                gap=np.linalg.norm(e-a*coeff,axis=0)/np.linalg.norm(e,axis=0)
                head.append(float(np.max(abs(gap-z[key][i,:3]))))
        w,h,_=solve_step(keep)
    m=Q@w
    sd=np.sqrt(sr*np.mean((abs(K@w)-y)**2,0)+1e-6)
    pred=gain*(sd*np.sqrt(2/np.pi)*np.exp(-.5*(m/sd)**2)+m*erf(m/(np.sqrt(2)*sd)))+z['phi'][6]
    head=max(*head,*mismatch[:2])
    assert head<1e-8,head
    return [float(head),float(max(mismatch)),float(np.max(abs(pred-z['S'+str(keep)+'raw'][i,:,:3])))]
def main(src,d):
    man={k:verify(src/k) for k in ['training','validation','prediction']}
    tr=src/'training'
    valid=src/'validation'
    pr=src/'prediction'
    lock=get(valid/'lock.json')
    assert get(pr/'open.json')['lock']==sha(valid/'lock.json')
    assert man['training']==lock['train_manifest']
    for k,v in lock['code'].items(): assert sha(HERE/k)==v
    fr=get(tr/'freeze.json')
    for k in ('PROTOCOL.md','solver.py','train.py','kernel.py','run.py'):
        file=HERE/k if k not in ('kernel.py','run.py') else HERE.parent/'cv_matched'/k
        assert sha(file)==fr['sha'][k]
    rng=np.random.default_rng(1218131)
    ix=np.concatenate([rng.integers(a,a+128,(5000,128)) for a in [0,128]],1)
    s=dict(np.load(pr/'support.npz'))
    Y=np.load(pr/'answers.npy')
    assert Y.shape==(256,64)
    var=Y.var(axis=1,ddof=1).clip(min=1e-8)
    rows={}; meta={}; checks={}; sens={}; comparison={}
    trainlog=[json.loads(v) for v in (tr/'steps.jsonl').read_text().splitlines()]
    assert len(trainlog)==2*2*2*192
    cost=get(pr/'time.json')
    def collect(x):return interval(x,ix)
    with np.load(valid/'valid.npz') as vv:
        assert len(vv.files)==32
        for k,info in lock['chosen'].items():
            for fname,vals in info['all'].items():
                np.testing.assert_allclose(vv[fname].mean(0),vals,rtol=1e-12,atol=1e-12)
            assert info['file']==min(info['all'],key=lambda a:info['all'][a][3])
            assert info['hash']==sha(tr/info['file'])
    def err(u):return ((u-Y)**2).mean(1)/var
    for name,info in lock['chosen'].items():
        seed,mode=name.split('_')
        keep=int(mode=='Full')
        z=dict(np.load(pr/(name+'.npz')))
        assert z['path'].shape==(256,100,32)
        checks[name]=[spot(z,s,i,keep) for i in (0,128)]
        tmp=np.exp(z['phi'][-1])
        ref=wt(z['S'+str(keep)+'rss'],tmp)
        quant=lambda a:np.quantile(a,[0,.05,.5,.95,1]).tolist()
        costs={}
        for init in ['flat','pulse']:
            selected=[j for j in trainlog if j['seed']==int(seed) and j['mode']==mode and j['init']==init]
            assert [r['step'] for r in selected]==list(range(1,193))
            grad=np.array([j['grad'] for j in selected])
            costs[init]=dict(seconds=sum(j['wall'] for j in selected),clip=int((grad>1).sum()),grad=quant(grad))
        meta[name]=dict(chosen=info['file'],valid=info['scores'],phi=z['phi'].tolist(),
            norm_feedback=np.linalg.norm(z['table'][:,1:],axis=0).tolist(),
            beta=quant(z['path']),transverse=quant(z['transverse']),bounded=quant(z['bounded']),
            near_zero=int((z['bounded']<1e-8).sum()),magnitude=quant(z['magnitude']),
            ms_per_task=1000*sum(cost[name]['native'])/256,train=costs)
        for arm in ['S0','S1','H0','H1']:
            p,r=z[arm+'raw'],z[arm+'rss']
            w=wt(r,tmp)
            np.testing.assert_allclose(w,z[arm+'weights'],atol=1e-11,rtol=1e-11)
            vals={}
            for R in [1,8,32]:
                u=p[:,:,:R]
                weights=wt(r[:,:R],tmp)
                yhat=(u*weights[:,None,:]).sum(2)
                vals[f'W{R}']=err(yhat)
                vals[f'U{R}']=err(u.mean(2))
                if R==32 and arm=='S'+str(keep):
                    np.testing.assert_allclose(yhat,z['pred'],atol=1e-11,rtol=1e-11)
            vals['fixed']=err((p*ref[:,None,:]).sum(2))
            e=(p-Y[:,:,None])/np.sqrt(64*var[:,None,None])
            G=e.transpose(0,2,1)@e
            vals['A']=np.trace(G,axis1=1,axis2=2)/32
            vals['C']=(G.sum((1,2))-32*vals['A'])/(32*31)
            vals['B']=vals['W32']-vals['U32']
            vals['ESS']=1/(w**2).sum(1)
            np.testing.assert_allclose(vals['U32'],(vals['A']+31*vals['C'])/32,atol=1e-12)
            np.testing.assert_allclose(vals['W32'],np.einsum('bi,bij,bj->b',w,G,w),atol=1e-12)
            rows[name+'_'+arm]=vals
        def diff(a,b):return {key:rows[a][key]-rows[b][key] for key in rows[a]}
        soft=diff(name+'_S0',name+'_S1')
        hard=diff(name+'_H0',name+'_H1')
        sens[name]={i:{q:collect(vals[q]) for q in ('A','C','W1','W8','W32','U32','fixed','B')} for i,vals in
            [('soft',soft),('hard',hard),('interaction',{q:soft[q]-hard[q] for q in soft})]}
    for seed in ['1218101','1218102']:
        dd=diff(seed+'_Reset_S0',seed+'_Full_S1')
        dd['single_contribution']=dd['A']/32
        dd['cross_contribution']=dd['C']*31/32
        dd['multigain']=dd['W32']-dd['A']
        comparison[seed]={k:collect(x) for k,x in dd.items()}
    means={k:{q:float(v.mean()) for q,v in r.items()} for k,r in rows.items()}
    d.mkdir(exist_ok=False)
    with (d/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['controller','task','image_id']+list(next(iter(rows.values()))))
        for key,row in rows.items():
            for i in range(256):w.writerow([key,i,s['ids'][i]]+[v[i] for v in row.values()])
    write(d/'summary.json',dict(manifests=man,unique_ids=int(len(np.unique(s['ids']))),checks=checks,
        metadata=meta,means=means,sensitivity=sens,primary=comparison,spectral_seconds=cost['spectral']))
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha={p.name:sha(p) for p in d.iterdir()}))
    print('Verified',verify(d))
    for a,b in comparison.items():print(a,b['W32'],b['C'],b['B'])
    for k,b in sens.items():print(k,b['soft']['W32'],b['interaction']['W32'])
if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
