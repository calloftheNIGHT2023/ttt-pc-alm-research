"""Independent score and trajectory replay. No imports from either solver or launcher."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math, json, hashlib, sys, time, traceback
import numpy as np
from scipy.special import expit,erf,softmax
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)

def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,obj):
    with p.open('x',encoding='utf-8') as f: json.dump(obj,f,allow_nan=False,indent=1)
def nmse(pred,y):
    return np.sum(np.square(y-pred),axis=1)/64/np.maximum(np.var(y,axis=1,ddof=1),1e-8)
def ci(x,index):
    d=np.mean(x[index],axis=1)
    return dict(mean=float(np.mean(x)),ci95=np.quantile(d,[.025,.975]).tolist(),
                family=np.quantile(d,[.025/8,1-.025/8]).tolist(),win=float(np.mean(x>0)))
def boot():
    r=np.random.default_rng(1217301)
    return np.concatenate([r.integers(s,s+128,(4000,128)) for s in [0,128]],axis=1)

def trajectory(K,Q,w,y,label,kind,c):
    # Direct original-coordinate SPD solve. No eigenspace, uses half-line costs.
    G=K.T@K
    scale=np.trace(G)/64
    mu=c['mu_pc']
    p=c['prox']*scale if kind=='soft' else 0.
    h=np.zeros_like(y)
    mode,reg=label.split('-')
    states=[]
    for t in range(100):
        z=K@w
        r=np.mean((np.abs(z)-y)**2)
        if reg=='mu': beta=mu
        elif reg.startswith('const'):beta=float(reg[5:])*scale
        else:
            name,amp=reg.split('_')
            if name=='tozero': beta=scale*float(amp)*(t==0)
            else:
                f={'pulse':t==0,'early':t<=9,'up':t/99,'down':(99-t)/99,
                   'period':t in range(0,100,10),'rss':min(r/max(np.mean(y*y),1e-16),1.)}
                beta=mu+float(amp)*scale*f[name]
        rho=2 if kind=='hard' else 1
        if mode!='full':h[:]=0
        center=z-h/rho
        s1=np.maximum((rho*center+2*y)/(rho+2),0)
        s2=np.minimum((rho*center-2*y)/(rho+2),0)
        e1=(s1-y)**2+rho*(center-s1)**2/2
        e2=(s2+y)**2+rho*(center-s2)**2/2
        if rho==2:
            s=np.where(e1<=e2,s1,s2)
            h=h+rho*(s-z)
        else:
            s=s2+(s1-s2)*expit((e2-e1)/(c['c']*r+1e-6))
            h=(h+s-z)/(1+c['g']*r)
        target=s if mode=='off' else s+h/rho
        w=np.linalg.solve(G+(p+beta)*np.eye(64),K.T@target+p*w)
        if t in (0,1,9,99):states.append(w)
    return states

def reduce(m,r,n):
    def pool(R):
        if n==192:
            return m[np.arange(len(m)),:,np.argmin(r[:,:R],axis=1)]
        ratio=r[:,:R]/np.maximum(np.min(r[:,:R],axis=1,keepdims=True),1e-12)
        return (m[:,:,:R]@softmax(-n*ratio/32,axis=-1)[:,:,None])[:,:,0]
    return pool(32),pool(8),m[:,:,0]

def audit(C,root,phase,output):
    start=time.perf_counter()
    is_sel=phase=='select'
    manifest=read(root/'manifest.json')
    assert read(root/'status.json')['stage']=='completed'
    for key,h in manifest['source'].items():assert hashfile(Path(__file__).with_name(key))==h
    p=root/'predictions.json'
    if is_sel:
        lock=read(root/'lock.json')
        assert lock['scores']==hashfile(root/'scores.json') and lock['predictions']==hashfile(p)
    else:
        lp=root.parent/'select/lock.json'
        assert read(root/'selection_hash.json')['sha256']==hashfile(lp)
        lock=read(lp)
    scores=read(root/'scores.json')
    pred=read(p)
    rows=pred['records']
    nb=8 if is_sel else 16
    seeds=[1217101,1217102] if is_sel else [1217201,1217202]
    assert len(rows)==nb*4
    assert [(r['seed'],r['n'],r['batch']) for r in rows]==[(s,n,j) for s in seeds for n in (128,192) for j in range(nb)]
    pre=C/'cv_native_preflight_v3'
    bp=pre/'pca_basis.pt'
    im=pre/'training_images.pt' if is_sel else C/'cv_confirmation_v1/test_images.pt'
    assert hashfile(bp)==manifest['inputs']['basis']
    assert hashfile(im)==manifest['inputs']['train' if is_sel else 'test']
    basis=torch.load(bp,weights_only=True)['basis']
    X=torch.load(im,weights_only=True)
    if is_sel:X=X[40000:50000]
    fixed=['mu','const0','const0.01','const0.1','const1','const10']
    dynamic=[a+'_'+str(b) for a in ['pulse','early','down','up','period','rss','tozero'] for b in [.1,1,10]]
    groups={}
    counters={'batch_inputs':0,'files':0,'trajectories':0,'scores':0}
    maxima={}
    def check(tag,x,y,tol=1e-10):
        err=np.max(np.abs(x-y)).item()
        maxima[tag]=max(maxima.get(tag,0),err)
        assert np.isfinite(err) and err<=tol,(tag,err,tol)
    for rec in rows:
        seed,n,i,pre=map(rec.get,['seed','n','batch','prefix'])
        assert time.perf_counter()-start<1800
        fi=root/(pre+'_support.npz')
        ft=root/(pre+'_answer.npy')
        assert hashfile(fi)==rec['input'] and hashfile(ft)==rec['target']
        with np.load(fi) as file: K,y,Q,W=[file[t] for t in ('K','y','Q','W')]
        Y=np.load(ft)
        if i==0:
            a=torch.Generator().manual_seed(seed*1000+n)
            h=torch.Generator().manual_seed(seed*1000+n+100000000)
        ids=torch.randint(10000,(8,),generator=a)
        assert ids.tolist()==rec['ids']
        raw=torch.randn(8,n+64,1024,generator=a)
        mag=torch.einsum('bnp,bp->bn',raw,X[ids]).abs()
        obs=(mag+.01*torch.randn(8,n+64,generator=a)).clamp_min(0)
        starts=torch.stack([.1*torch.randn(8,64,generator=h)/8 for j in range(32)],-1)
        for actual,expected in zip([K,y,Q,W,Y],[raw[:,:n]@basis.T,obs[:,:n],raw[:,n:]@basis.T,starts,mag[:,n:]]):
            assert np.array_equal(actual,expected.numpy())
        counters['batch_inputs']+=1
        assert len(rec['files'])==4
        if i==0: V=torch.linalg.eigh(torch.from_numpy(K).mT@torch.from_numpy(K))[1].numpy()
        for name,info in rec['files'].items():
            outer,kind=name.split('_')
            key=f'{outer}/{n}/{kind}'
            c=pred['params'][outer]
            L=lock['choices'][key]
            tags=['full-mu','reset-mu']+(['off-mu'] if kind=='soft' else [])
            if is_sel:tags+=['reset-'+q for q in fixed[1:]+dynamic]
            else:tags+=['reset-'+L['dynamic'],'reset-'+L['fixed'],'full-'+L['dynamic']]
            assert set(info['timings'])==set(tags)
            fp=root/f'{pre}_{name}.npz'
            assert hashfile(fp)==info['sha']
            counters['files']+=1
            group=groups.setdefault(key,dict(scores={},obstruction={},wall={}))
            with np.load(fp) as z:
                for method,wall in info['timings'].items():
                    group['wall'].setdefault(method,[]).append(wall)
                    def field(tag):return z[method+'__'+tag]
                    values=group['scores'].setdefault(method,{})
                    for tag in (['s100'] if is_sel else ['s2','s10','s30','s100','r8','r1','alternative']):
                        values.setdefault(tag,[]).extend(nmse(field(tag),Y))
                        counters['scores']+=8
                    if not is_sel:
                        mq,r=field('mq'),field('rss')
                        sd=np.sqrt(c['sr']*r[:,None,:]+1e-6)
                        fold=sd*np.sqrt(2/np.pi)*np.exp(-.5*(mq/sd)**2)+mq*erf(mq/(np.sqrt(2)*sd))
                        calibrated=fold*c['cal'][0]+c['cal'][1]
                        main,other=(np.abs(mq),calibrated) if kind=='hard' else (calibrated,np.abs(mq))
                        check('unmixed',main,field('raw'))
                        for a1,a2 in zip(reduce(main,r,n),('s100','r8','r1')):check('readout',a1,field(a2))
                        check('readout',reduce(other,r,n)[0],field('alternative'))
                        unmixed=np.mean((main-Y[:,:,None])**2,axis=1)/np.maximum(np.var(Y,axis=1,ddof=1),1e-8)[:,None]
                        values.setdefault('single_mean',[]).extend(unmixed.mean(1))
                        values.setdefault('rss_mean',[]).extend(r.mean(1))
                    if i==0:
                        trace=trajectory(K[0],Q[0],W[0,:,0],y[0],method,kind,c)
                        for t,u in zip(['first','second','tenth','last'],trace):
                            check('direct_'+t,V[0]@field(t)[0,:,0],u,1e-7 if t!='last' else np.inf)
                        counters['trajectories']+=1
                if not is_sel:
                    for tag in ('diff','gap','flip'):
                        group['obstruction'].setdefault(tag,[]).extend(z['obstruction__'+tag].reshape(-1))
                if i==0:
                    check('same_first',z['full-mu__first'],z['reset-mu__first'],0.)
    means={}
    contrasts={}
    idx=boot()
    pairs={}
    for key,group in groups.items():
        sc=group['scores']
        for m,v in sc.items():
            check('nmse',np.array(v['s100']),np.array(scores[key][m]))
        means[key]={m:{name:float(np.mean(x)) for name,x in row.items()} for m,row in sc.items()}
        choices=lock['choices'][key]
        if is_sel:
            for name,menu in [('fixed',fixed),('dynamic',dynamic),('combined',fixed+dynamic)]:
                assert min(menu,key=lambda x:means[key]['reset-'+x]['s100'])==choices[name]
        else:
            def cmp(m,ref,tag):
                delta=np.asarray(sc[m][tag])-np.asarray(sc[ref][tag])
                pairs[f'{key}/{m}/{ref}/{tag}']=delta
                return ci(delta,idx)
            base='full-mu'
            contrasts[key]={}
            for name,m in [('same','reset-mu'),('fixed','reset-'+choices['fixed']),('dynamic','reset-'+choices['dynamic']),
                          ('best','reset-'+choices['combined']),('dynamic_pair','reset-'+choices['dynamic']),('off','off-mu')]:
                if m not in sc:continue
                reference='full-'+choices['dynamic'] if name=='dynamic_pair' else base
                contrasts[key][name]={tag:cmp(m,reference,tag) for tag in sc[m]}
            obs=group['obstruction']
            nz=np.asarray(obs['diff'])>1e-12
            gap=np.asarray(obs['gap'])
            contrasts[key]['second_step']=dict(nonzero=int(nz.sum()),total=len(nz),flip=float(np.mean(obs['flip'])),
                median_gap=float(np.median(gap[nz])) if nz.any() else None,unmatched_fraction=float(np.mean((gap>1e-7)&nz)))
            contrasts[key]['median_batch_ms']={m:float(np.median(v)*1000) for m,v in group['wall'].items()}
    result=dict(phase=phase,choices=lock['choices'],means=means,contrasts=contrasts,
                median_factor_ms=float(np.median([r['factor_s'] for r in rows])*1000),
                median_sample_ms=float(np.median([r['sample_s'] for r in rows])*1000))
    if pairs:
        np.savez(output/'paired.npz',**pairs)
        primary=[v[c]['s100']['family'][0]>0 for key,v in contrasts.items() if '/128/' in key for c in ['same','best']]
        assert len(primary)==8
        result['primary_positive']=sum(primary)
        print('primary positive:',sum(primary),'/ 8',flush=True)
        for key,v in sorted(contrasts.items()):
            print(key,'full',round(means[key]['full-mu']['s100'],6),'delta, matched / best / dynamic',
                  *[round(v[c]['s100']['mean'],6) for c in ('same','best','dynamic')],flush=True)
    save(output/'summary.json',result)
    hashes={file.name:hashfile(file) for file in (root/'manifest.json',root/'predictions.json',root/'scores.json',output/'summary.json')}
    if pairs:hashes['paired.npz']=hashfile(output/'paired.npz')
    report=dict(audit='passed',script=hashfile(Path(__file__)),counts=counters,errors=maxima,hashes=hashes,
                selection_hash=hashfile(root/'lock.json' if is_sel else root.parent/'select'/'lock.json'),seconds=time.perf_counter()-start)
    save(output/'audit.json',report)
    print(report,flush=True)
if __name__=='__main__':
    assert __debug__
    stage,C,O=sys.argv[1:4]
    root=Path(O)/stage
    dest=root if len(sys.argv)==4 else Path(sys.argv[4])
    if dest!=root:dest.mkdir(exist_ok=False)
    audit(Path(C),root,stage,dest)
