from core_order import *
import audit_rows as audit
def read(f):
    with (R/'score'/f).open() as g:return list(csv.DictReader(g))
@torch.no_grad()
def main():
    guard()
    seq=['freeze','pre','train','plan','inputs','times','pred','score']
    hashes={k:verify(R/k) for k in seq}
    dates=[get(R/k/'manifest.json')['utc'] for k in seq]
    assert dates==sorted(dates)
    rec=get(R/'score/summary.json')
    assert rec['script']==sha(H/'score_order.py') and hashes==rec['stages']|{'score':hashes['score']}
    plan=get(R/'plan/dev.json');tm=get(R/'times/lock.json')
    assert plan['script']==sha(H/'bench_order.py')
    a=dict(np.load(R/'inputs/data.npz'));y=np.load(R/'score/truth.npy')
    p=dict(np.load(R/'pred/raw.npz'));N=dict(np.load(R/'pred/noise.npz'))
    err=dict(np.load(R/'score/errors.npz'))
    out=audit.rebuild(a,y,PATHS,CAL,TEST)
    print('rebuilt',out,flush=True)
    train=dict(np.load(R/'pre/train.npz'))
    assert np.unique(train['route']).size==3
    dev=contexts(DEV,**dict(np.load(R/'pre/anchors.npz')))
    dy=labels(DEV,dev)
    def avg(a,v):return np.array([v[a['route']==j].mean() for j in range(4)])
    stat=prederr=probeerr=windowerr=deverr=0.
    curves={r['tag']:r for r in read('curves.csv')}
    assert set(curves)==set(p)==set(err)
    for s,n in models():
        m=model(s,n)
        def run(a):
            return np.concatenate([forward(m,inputs(a,slice(i,i+256))).numpy() for i in range(0,len(a['Y']),256)],axis=1)
        pred=run(a);d=run(dev)
        for k in steps(n):
            tag=key(s,n,k);v=pred[k-1];row=curves[tag]
            prederr=max(prederr,np.max(abs(p[tag]-v)))
            point=((p[tag]-y)**2).sum(1)/3
            windowerr=max(windowerr,np.max(abs(point-err[tag])))
            t=np.percentile(tm['us'][tag],[10,50,90])
            assert len(tm['us'][tag])==31
            scores=np.array([float(row[f]) for f in ['p10','us','p90']])
            routes=100*np.sqrt(avg(a,point))
            stat=max(stat,np.max(abs(scores-t)),abs(float(row['cm'])-np.sqrt(np.mean(routes**2))),np.max(abs(routes-[float(row[x]) for x in TEST])))
            delta=abs(100*np.sqrt(avg(dev,((d[k-1]-dy)**2).mean(1)).mean())-float(row['dev_cm']))
            deverr=max(deverr,delta)
        subset=[k for k in steps(n) if key(s,n,k) in N]
        if subset:
            for j,(t,b,c) in enumerate((t,b,c) for t in (.04,.02) for b,c in [(1,1),(-1,-1),(1,-1),(-1,1)]):
                z=a['Y'].copy();z[:,3]+=t*b;z[:,4]+=t*c
                assert np.array_equal(z[:,:3],a['Y'][:,:3])
                pp=run({**a,'Y':z})
                for k in subset:probeerr=max(probeerr,np.max(abs(pp[k-1]-N[key(s,n,k)][j])))
        if n=='CV':print('replay',s,prederr,probeerr,flush=True)
    assert max(prederr,deverr,probeerr)<1e-7 and max(windowerr,stat)<1e-10
    count=0
    for row in read('deployed.csv'):
        s=int(row['seed']);B=float(row['budget']);pol=row['policy']
        opts=[key(s,n,k) for n in FAMS[row['family']] for k in steps(n)]
        opts=[k for k in opts if float(curves[k]['dev_us'])<=B and (pol=='dev' or float(curves[k]['p90' if pol=='tail' else 'us'])<=B)]
        best=min(opts,key=lambda k:(float(curves[k]['dev_cm']),float(curves[k]['dev_us']),k),default='')
        assert row['tag']==best,(best,row)
        count+=1
    checks={};gap=decomp=0.
    for tag,m in N.items():
        mu=m[:4].mean(0)
        b=mu-p[tag];v=np.mean(np.var(m[:4],axis=0),axis=-1)
        vals=dict(clean=err[tag],var=v,energy=((m[:4]-p[tag])**2).mean((0,2)),
                  risk=((m[:4]-y)**2).mean((0,2)),bias=(b*b).mean(1),align=2*(b*(p[tag]-y)).mean(1))
        vals['even']=np.mean(((m[[0,2]]+m[[1,3]])/2-p[tag])**2,axis=(0,2))
        vals['linear']=np.mean((m[[4,6]]-m[[5,7]])**2,axis=(0,2))
        vals['higher']=v-vals['linear']
        decomp=max(decomp,np.max(abs(vals['risk']-vals['clean']-vals['var']-vals['bias']-vals['align'])))
        checks[tag]=vals
    intervals=0;cache={}
    for row in read('contrasts.csv'):
        l,r,k=row['candidate'],row['reference'],row['field']
        if k=='clean':delta=err[r]-err[l]
        elif l in checks and r in checks and k in checks[l]:delta=checks[r][k]-checks[l][k]
        else:continue
        tag=(l,r,k)
        if tag not in cache:cache[tag]=audit.resample(a,delta)
        gap=max(gap,max(abs(v-float(row[j])) for v,j in zip(cache[tag],['mean','lo','hi'])))
        gap=max(gap,np.max(abs(avg(a,delta)-[float(row[n]) for n in TEST])))
        intervals+=1
    assert gap<1e-10 and decomp<1e-10
    out.update(hashes=hashes,script=sha(Path(__file__)),ntrain=len(train['Y']),ndev=len(dy),choices=count,intervals=intervals,
               primary_scalars=len(p)*len(y)*3,probe_scalars=len(N)*8*len(y)*3,forward_gap=float(prederr),stress_gap=float(probeerr),
               window_gap=float(windowerr),stat_gap=float(stat),dev_gap=float(deverr),ci_gap=float(gap),identity_gap=float(decomp))
    d=R/'verify'
    if not d.exists():
        d.mkdir();write(d/'checks.json',out);seal(d)
    else:verify(d);assert get(d/'checks.json')==out
    print('verified',out,flush=True)
if __name__=='__main__':main()
