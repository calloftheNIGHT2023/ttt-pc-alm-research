"""Standalone re-scoring with NumPy/SciPy. Never imports torch."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib,csv
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.special import expit,erf,softmax
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('PC_VISION_ROOT',HERE.parents[1]/'results'/'cv_pretrained_20261218'))
SEEDS=[1218301,1218302]
GEOS=['raw','white']
ARMS=['Full','Reset','Ridge']
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(p):return [json.loads(v) for v in p.read_bytes().splitlines()]
def write(p,value):
    with p.open('x') as f: json.dump(value,f,indent=1,allow_nan=False)
def files(d):return {p.name:sha(p) for p in d.iterdir() if p.is_file() and p.name!='manifest.json'}
def verify(d):
    assert get(d/'manifest.json')['sha']==files(d),d
    return sha(d/'manifest.json')
def seal(d):
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    return verify(d)
def direct(z,key,i):
    K,Q,y,w=z['K'][i],z['Q'][i],z['y'][i,:,None],z['W'][i,:,:3]
    mu,c,g,prox,sr,gain,_,temp=np.exp(z[key+'phi'])
    G=K.T@K
    sc=G.trace()/64
    p=sc*prox
    h=0.
    prev=power=np.mean(y*y)+1e-6
    for b,d,f in z[key+'table']:
        pred=K@w
        r=((np.abs(pred)-y)**2).mean(0)
        gamma=sc*np.exp(np.clip(b+d*np.log((r+1e-6)/power)+f*np.log((r+1e-6)/prev),-16,5))
        prev=r+1e-6
        a=pred-int('_Full_' in key)*h
        tau=c*r+1e-6
        u=abs(a)
        act=np.where(u<=2*y,(a+2*y*np.tanh(2*y*a/(3*tau)))/3,
                 np.sign(a)*(2*y+u)/3*expit((2*y+u)**2/(6*tau)))
        s=np.sign(act)*np.minimum(abs(act),np.maximum(2,8*r/power)*u)
        h=(s-a)/(1+g*r)
        rhs=K.T@(s+h)+(p+int('_Ridge_' not in key)*gamma)*w
        w=np.stack([np.linalg.solve(G+np.eye(64)*(mu+p+coef),t) for t,coef in zip(rhs.T,gamma)],1)
    r=((abs(K@w)-y)**2).mean(0)
    out=Q@w
    sd=np.sqrt(sr*r+1e-6)
    yhat=gain*(np.sqrt(2/np.pi)*sd*np.exp(-.5*(out/sd)**2)+out*erf(out/(np.sqrt(2)*sd)))+z[key+'phi'][6]
    return [float(np.max(abs(yhat-z[key+'chains'][i,:,:3]))),float(np.max(abs(r-z[key+'rss'][i,:3])))]
def geometry(K):
    v=np.linalg.svd(K,compute_uv=False)**2
    q=v/(v+v.mean(1,keepdims=True))
    return np.column_stack([v[:,0]/v[:,-1],q.sum(1),q[:,0],v[:,-1],v[:,0]])
def training_stats(part):
    assert part
    g=np.array([r['grad'] for r in part])
    expected=np.hypot(np.linalg.norm([r['phi'] for r in part],axis=1),[r['table'] for r in part])
    np.testing.assert_allclose(g,expected,rtol=4e-6)
    return dict(n=len(g),over=int(np.sum(g>1)),frac=float(np.mean(g>1)),median=float(np.median(g)),p95=float(np.quantile(g,.95)),
                peak=float(g.max()),secs=sum(t['seconds'] for t in part),nmse=float(np.mean([r['nmse'] for r in part])))
def stats(terms):
    rng=np.random.default_rng(1218331)
    ix=np.hstack([rng.integers(x,x+128,(5000,128)) for x in [0,128]])
    def ci(v):
        lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
        return [float(v.mean()),float(lo),float(hi)]
    measures={}
    for s in SEEDS:
        for geo in GEOS:
            full=terms[f'{geo}_Full_{s}']
            reset=terms[f'{geo}_Reset_{s}']
            ridge=terms[f'{geo}_Ridge_{s}']
            measures[f'{geo}_{s}']={
              'Reset-Full':ci(reset['amp']-full['amp']),'Ridge-Full':ci(ridge['amp']-full['amp']),
              'history_F':ci(full['swap']-full['amp']),'history_R':ci(reset['amp']-reset['swap']),
              'ACC_F-Reset':ci(full['acc']-reset['acc']),'ACC_F-Ridge':ci(full['acc']-ridge['acc']),
              'ACC_F-linear':ci(full['acc']-terms[geo+'_linear']['acc'])}
            if geo=='white':
                wf=full['same_start']
                measures[f'{geo}_{s}']['match_Reset-Full']=ci(reset['same_start']-wf)
                measures[f'{geo}_{s}']['match_Ridge-Full']=ci(ridge['same_start']-wf)
        differences={a:terms[f'white_{a}_{s}']['amp']-terms[f'raw_{a}_{s}']['amp'] for a in ARMS}
        measures['white-raw_'+str(s)]={k:ci(v) for k,v in differences.items()}
        for b in ('Reset','Ridge'):
            measures['white-raw_'+str(s)]['gain_'+b]=ci(differences[b]-differences['Full'])
    return measures
def main():
    d=ROOT/'audit'
    src={}
    for name in ['features','test_features','preflight','validation','pred_raw','pred_white']:
        src[name]=verify(ROOT/name)
    lock=get(ROOT/'validation'/'lock.json')
    for f,v in lock['sha'].items():assert sha(HERE/f)==v
    lockhash=sha(ROOT/'validation'/'lock.json')
    assert get(ROOT/'test_features'/'freeze.json')['lock']==lockhash
    training={};train_ids={};valid={}
    times={};measure={};extra={};tasks={};chosen={}
    ref={}
    for geo in GEOS:
        for arm in ARMS:
            name=geo+'_'+arm
            tr=ROOT/name
            dev=ROOT/('dev_'+name)
            src[name]=verify(tr)
            src['dev_'+name]=verify(dev)
            assert src['dev_'+name]==lock['sources'][name]
            assert get(dev/'freeze.json')['training']==src[name]
            history=log(tr/'steps.jsonl')
            failures=get(tr/'failures.json')
            for r in history:
                t=(r['seed'],r['step'])
                assert train_ids.setdefault(t,r['input_hash'])==r['input_hash']
            with np.load(dev/'tasks.npz') as scores:
                for seed in SEEDS:
                    key=f'{name}_{seed}'
                    chosen[key]=lock['models'][key]['fn']
                    v=lock['models'][key]
                    assert sha(tr/v['fn'])==v['sha']
                    assert v['fn']==min(v['all'],key=lambda f:scores[f].mean())
                    for f,t in v['all'].items():
                        np.testing.assert_allclose(scores[f].mean(),t,atol=1e-12,rtol=1e-12)
                    valid[key]=v['all'][v['fn']]
                    r=[a for a in history if a['seed']==seed]
                    training[key]={'all':training_stats(r),'failures':[a for a in failures if a['seed']==seed]}
                    for init in ['flat','pulse']:
                        sub=[a for a in r if a['init']==init]
                        assert [a['step'] for a in sub]==list(range(1,len(sub)+1))
                        assert len(sub)==192 or training[key]['failures']
                        if sub:training[key][init]=training_stats(sub)
        pred=ROOT/('pred_'+geo)
        assert get(pred/'open.json')['lock']==lockhash
        times[geo]={k:sum(v)*1000/(512 if k=='shared' else 256) for k,v in get(pred/'timing.json').items()}
        for kind in ['amp','binary']:
            z=dict(np.load(pred/(kind+'.npz')))
            Y=np.load(pred/(kind+'_answers.npy'))
            assert Y.shape==(256,64)
            for field,val in [('ids',z['ids']),('w',z['W']),(kind+'_Y',Y),(kind+'_y',z['y'])]:
                if field not in ref:ref[field]=val
                assert np.array_equal(ref[field],val)
            assert all(len(np.unique(a))==192 for a in z['ids'])
            def err(v):return np.mean((v-Y)**2,1)/Y.var(1,ddof=1).clip(min=1e-8)
            def acc(v):return np.mean((v>=.5)==Y,1)
            if kind=='amp':
                geom=geometry(z['K'])
                np.testing.assert_allclose(geom,z['geometry'],atol=1e-8,rtol=1e-8)
                measure[geo]=dict(median=np.median(geom,0).tolist(),mean=geom.mean(0).tolist())
                tasks[geo+'_geometry']={k:geom[:,i] for i,k in enumerate(['condition','df','qmax','mineig','maxeig'])}
            else:
                tasks[geo+'_linear']=dict(acc=acc(z['linear']))
                for i in [0,128]:
                    X=z['K'][i];y=z['y'][i];a=X-X.mean(0)
                    coef=np.linalg.solve(a.T@a+np.eye(64),a.T@(y-y.mean()))
                    np.testing.assert_allclose((z['Q'][i]-X.mean(0))@coef+y.mean(),z['linear'][i],atol=1e-10)
            for key in lock['models']:
                if not key.startswith(geo+'_'):continue
                r=z[key+'rss']
                wt=softmax(-np.exp(z[key+'phi'][-1])*r/r.min(1,keepdims=True).clip(min=1e-12),axis=1)
                P=(wt[:,None]*z[key+'chains']).sum(2)
                np.testing.assert_allclose(wt,z[key+'wt'],atol=1e-10,rtol=1e-10)
                np.testing.assert_allclose(P,z[key+'pred'],atol=1e-10,rtol=1e-10)
                extra[kind+key]=[direct(z,key,i) for i in [0,128]]
                entry=tasks.setdefault(key,{})
                if kind=='amp':
                    entry['amp']=err(P)
                    if key+'swap' in z:entry['swap']=err(z[key+'swap'])
                    if key+'same_start' in z:entry['same_start']=err(z[key+'same_start'])
                else:entry['acc']=acc(P)
    means={k:{n:float(v.mean()) for n,v in val.items()} for k,val in tasks.items()}
    comparisons=stats(tasks)
    d.mkdir(exist_ok=False)
    with (d/'tasks.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['model','metric','task','value'])
        for k,v in tasks.items():
            for field,x in v.items():writer.writerows((k,field,i,t) for i,t in enumerate(x))
    write(d/'summary.json',dict(hashes=src,chosen=chosen,training=training,valid=valid,unique_train_batches=len(train_ids),
          n_images=int(np.unique(ref['ids']).size),geometry=measure,means=means,comparisons=comparisons,ms_per_task=times,direct=extra))
    print('audit',seal(d))
    print(measure)
    for k,v in comparisons.items():print(k,v)
if __name__=='__main__':main()
