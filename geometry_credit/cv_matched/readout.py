"""Post-hoc algebra on stored, paired chains. Never modifies the frozen selection."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
from scipy.special import softmax
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def weights(r,n):
    if n==192:return np.eye(32)[np.argmin(r,axis=1)]
    return softmax(-4*r/np.maximum(r.min(1,keepdims=True),1e-12),axis=1)
def main(root):
    tic=time.perf_counter()
    out=root/'readout'
    out.mkdir(exist_ok=False)
    c=root/'confirm'
    meta=get(c/'audit.json')
    assert meta['audit']=='passed' and sha(c/'predictions.json')==meta['hashes']['predictions.json']
    report=get(c/'summary.json')
    rows=get(c/'predictions.json')
    seen={}
    errors=[]
    for rec in rows['records']:
        pre=rec['prefix']
        n=rec['n']
        targets=c/(pre+'_answer.npy')
        assert sha(targets)==rec['target']
        y=np.load(targets)
        den=y.var(1,ddof=1).clip(1e-8)
        def err(p,w):
            return np.mean((np.einsum('bqr,br->bq',p,w)-y)**2,axis=1)/den
        def avg_loss(p):
            return np.mean((p-y[:,:,None])**2,axis=(1,2))/den
        def disp(p):
            return np.mean(p.var(2),axis=1)/den
        for model,info in rec['files'].items():
            seed,kind=model.split('_')
            key=f'{seed}/{n}/{kind}'
            dyn=report['choices'][key]['dynamic']
            path=c/f'{pre}_{model}.npz'
            assert sha(path)==info['sha']
            with np.load(path) as z:
                if rec['batch']==0:
                    # For a shared previous state, the desired scalar is mu - <u,e>/||u||^2.
                    mu=rows['params'][seed]['mu_pc']
                    e=z['full-mu__rhs']-z['reset-mu__rhs']
                    u=z['full-mu__second']
                    beta=(mu-np.sum(u*e,axis=1)/np.sum(u*u,axis=1)).clip(0)
                    gap=np.linalg.norm(e+(beta-mu)[:,None,:]*u,axis=1)/np.linalg.norm(e,axis=1)
                    errors.append(float(np.max(np.abs(gap-z['obstruction__gap']))))
                for tag,left,right in [('same','full-mu','reset-mu'),('dynamic','full-mu','reset-'+dyn),('dynamic_pair','full-'+dyn,'reset-'+dyn)]:
                    A,B=z[left+'__raw'],z[right+'__raw']
                    a,b=weights(z[left+'__rss'],n),weights(z[right+'__rss'],n)
                    U=np.ones_like(a)/32
                    delta=avg_loss(B)-avg_loss(A)
                    diversity=disp(A)-disp(B)
                    uniform=err(B,U)-err(A,U)
                    gainA=err(A,U)-err(A,a)
                    gainB=err(B,U)-err(B,b)
                    reweight=gainA-gainB
                    total=err(B,b)-err(A,a)
                    errors.append(float(np.abs(delta+diversity+reweight-total).max()))
                    group=seen.setdefault(key,{}).setdefault(tag,{})
                    for term,val in dict(total=total,individual=delta,dispersion=diversity,uniform=uniform,reweight=reweight,
                        shared_A=err(B,a)-err(A,a),shared_B=err(B,b)-err(A,b),effective_A=1/(a*a).sum(1),effective_B=1/(b*b).sum(1),
                        gain_A=gainA,gain_B=gainB).items():
                        group.setdefault(term,[]).extend(val)
    g=np.random.default_rng(1217301)
    idx=np.hstack([g.integers(a,a+128,(4000,128)) for a in (0,128)])
    summary={}
    with np.load(c/'paired.npz') as stored:
        for key,values in seen.items():
            dyn=report['choices'][key]['dynamic']
            for tag,terms in values.items():
                left='full-'+(dyn if tag=='dynamic_pair' else 'mu')
                right='reset-'+('mu' if tag=='same' else dyn)
                errmax=np.max(np.abs(np.array(terms['total'])-stored[f'{key}/{right}/{left}/s100']))
                errors.append(float(errmax))
                for name,x in terms.items():
                    q=np.quantile(np.mean(np.asarray(x)[idx],axis=1),[.025,.975])
                    summary.setdefault(key,{}).setdefault(tag,{})[name]=[float(np.mean(x)),*q.tolist()]
    assert max(errors)<1e-10 and time.perf_counter()-tic<120
    report=dict(protocol=sha(Path(__file__).with_name('READOUT_PROTOCOL.md')),source=sha(Path(__file__)),
        main=sha(c/'summary.json'),seconds=time.perf_counter()-tic,max_error=max(errors),summary=summary)
    with (out/'summary.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=1)
    for key in sorted(summary):
        print(key,*(round(summary[key]['dynamic'][x][0],5) for x in
          ['individual','dispersion','uniform','reweight','total','effective_A','effective_B']))
    print('max error',max(errors))
if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))
