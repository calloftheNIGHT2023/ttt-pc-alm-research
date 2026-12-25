from select_core import *
from bench_select import INTER
from score_select import STAGES
def table(n):
    with (R/'score'/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def export():
    stages={k:verify(R/k) for k in STAGES+['score','verify']}
    info=get(R/'verify/checks.json')
    assert info['script']==sha(Path(__file__)) and stages==info['stages']|{'verify':stages['verify']}
    data={k.replace('/','_'):(R/k).read_bytes() for k in ['freeze/record.json','pre/checks.json','build/build.json','train/history.json',
       'plan/dev.json','inputs/config.json','times/lock.json','pred/config.json','score/summary.json','verify/checks.json']+['score/'+k+'.csv' for k in ['gates','station','curves','contrasts','deployed']]}
    d=H/'evidence'
    if not d.exists():
        d.mkdir()
        for k,v in data.items():
            with (d/k).open('xb') as f:f.write(v)
        write(d/'chain.json',stages);seal(d)
    assert get(d/'chain.json')==stages
    for k,v in data.items():assert (d/k).read_bytes()==v
    print('evidence',verify(d))
@torch.no_grad()
def run():
    guard()
    stages={k:verify(R/k) for k in STAGES+['score']}
    ts=[get(R/k/'manifest.json')['utc'] for k in STAGES+['score']]
    assert ts==sorted(ts)
    assert get(R/'score/summary.json')['stages']|{'score':stages['score']}==stages
    assert sha(H/'score_select.py')==get(R/'score/summary.json')['script']
    plan=get(R/'plan/dev.json');tm=get(R/'times/lock.json')
    assert plan['script']==sha(H/'bench_select.py')
    a=dict(np.load(R/'inputs/data.npz'));P=dict(np.load(R/'pred/raw.npz'));C=dict(np.load(R/'pred/intervene.npz'))
    y=np.load(R/'score/truth.npy')
    checks=audit.rebuild(a,y,o.PATHS,o.CAL,TEST)
    print('reconstructed',checks,flush=True)
    dev=o.contexts(o.DEV,**dict(np.load(o.R/'pre/anchors.npz')))
    dy=o.labels(o.DEV,dev)
    def avg(a,v):return np.array([v[a['route']==j].mean() for j in range(4)])
    err=dict(np.load(R/'score/errors.npz'));cur={r['tag']:r for r in table('curves')}
    assert set(P)==set(cur)==set(err)
    gap=dvg=wg=sg=ing=0.
    for s in SEEDS:
        for n in ARMS:
            m=net(s,n)
            def predict(x):
                def f(i):
                    args=inputs(x,slice(i,i+192))
                    return (m(*args,allsteps=True) if n in NEW else forward(m,args)).numpy()
                return np.concatenate([f(i) for i in range(0,len(x['Y']),192)],1)
            v=predict(a);d=predict(dev)
            for k in steps(n):
                tag=key(s,n,k)
                gap=max(gap,abs(P[tag]-v[k-1]).max())
                point=np.sum((P[tag]-y)**2,axis=1)/3
                wg=max(wg,np.max(abs(point-err[tag])))
                dv=100*np.sqrt(avg(dev,np.sum((d[k-1]-dy)**2,axis=1)/3).mean())
                dvg=max(dvg,abs(dv-plan['dev_cm'][tag]))
                tm1=np.percentile(tm['us'][tag],[10,50,90])
                assert len(tm['us'][tag])==31 and len(plan['us'][tag])==11
                r=cur[tag];routes=100*np.sqrt(avg(a,point))
                sg=max(sg,abs(np.sqrt((routes**2).mean())-float(r['cm'])),np.max(abs(routes-[float(r[j]) for j in TEST])),
                       np.max(abs(tm1-[float(r[f]) for f in ['p10','us','p90']])),abs(np.median(plan['us'][tag])-float(r['dev_us'])))
            if n=='Select':
                for name in INTER:
                    for i in range(0,len(y),256):
                        q=m(*inputs(a,slice(i,i+256)),intervene=name)[-1].numpy()
                        ing=max(ing,abs(C[f'{s}_{name}'][i:i+256]-q).max())
                assert abs(C[f'{s}_original']-P[key(s,'Select',8)]).max()<1e-8
        print(s,'max gap',gap,dvg,ing,flush=True)
    assert max(ing,gap,dvg)<1e-7 and max(sg,wg)<1.e-9
    deploy=table('deployed')
    for r in deploy:
        s=int(r['seed']);b=float(r['budget']);pol=r['policy']
        opts=[key(s,n,k) for n in FAMS[r['family']] for k in steps(n)]
        opts=[k for k in opts if float(cur[k]['dev_us'])<=b and (pol=='dev' or float(cur[k]['us' if pol=='median' else 'p90'])<=b)]
        tag=min(opts,key=lambda k:(float(cur[k]['dev_cm']),float(cur[k]['dev_us']),k),default='')
        assert tag==r['tag']
    rng=np.random.default_rng(1222334)
    mats=[]
    for j in range(4):
        ix=np.flatnonzero(a['route']==j)
        _,block=np.unique(a['time'][ix,0]//5,return_inverse=True)
        nb=int(block.max())+1
        counts=np.stack([np.bincount(row,minlength=nb) for row in rng.choice(nb,size=(5000,nb))])
        basis=np.eye(nb)[block];mats.append((ix,basis,counts/(counts@basis.sum(0))[:,None]))
    def confidence(data):
        blocks=np.mean([(data[ix]@mat)@weights.T for ix,mat,weights in mats],0)
        return np.percentile(blocks,[2.5,97.5])
    cache={};cg=0.;pairs=table('contrasts')
    data=P|C
    for r in pairs:
        tags=(r['candidate'],r['reference'])
        x,z=(data[t] for t in tags)
        if tags not in cache:
            delta=x-z
            diff=(delta*(2*y-x-z)).mean(1)
            vals=avg(a,diff)
            cache[tags]=np.r_[vals.mean(),confidence(diff),vals,(vals.sum()-vals)/3]
        exp=np.array([float(r[k]) for k in ['mean','lo','hi']+TEST+['omit_'+n for n in TEST]])
        cg=max(cg,np.max(abs(exp-cache[tags])),abs(float(r['align'])-float(r['energy'])-float(r['mean'])))
    for r in table('station'):
        s=r['seed'];z=C[s+'_trace'][-1]
        ret=(z[:,:,:,0]-z[:,:,:,1]).sum(1)/8
        D=np.stack([((C[s+'_restore'+str(j)]-y)**2-(C[s+'_original']-y)**2).sum(1)/3 for j in range(5)],1)
        mask={'up':ret>1e-10,'down':ret< -1e-10,'all':abs(ret)>1e-10}[r['direction']]
        if r['sign']!='any':mask=mask & ((D>1e-12) if r['sign']=='helps' else (D< -1e-12))
        assert mask.sum()==int(r['count'])
        v=(mask*D).mean(1)
        cg=max(cg,abs(avg(a,v).mean()-float(r['mean'])),np.max(abs(confidence(v)-[float(r[k]) for k in ['lo','hi']])))
    assert cg<1e-10,cg
    checks.update(script=sha(Path(__file__)),stages=stages,scalar_count=len(P)*y.size,controls=len(INTER)*len(SEEDS)*y.size,
                  forward_gap=float(gap),dev_gap=float(dvg),window_gap=float(wg),table_gap=float(sg),intervention_gap=float(ing),ci_gap=float(cg),
                  choices=len(deploy),contrasts=len(pairs))
    d=R/'verify'
    if not d.exists():d.mkdir();write(d/'checks.json',checks);seal(d)
    else:verify(d);assert get(d/'checks.json')==checks
    print(checks)
    export()
if __name__=='__main__':run()
