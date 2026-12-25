from curve import *
import csv
def rows(file):
    with (R/'score'/file).open() as f:return list(csv.DictReader(f))
def near(x,y,eps=1.e-8):
    assert abs(float(x)-float(y))<eps,(x,y)
def main():
    guard()
    links={n:verify(R/n) for n in 'freeze build pre train plan inputs times pred score diagnostic'.split()}
    assert all(links[n]==h for n,h in get(R/'score/summary.json')['stages'].items())
    assert get(R/'score/summary.json')['code']==sha(H/'score.py')
    assert get(R/'diagnostic/verify.json')['script']==sha(H/'attribution.py')
    assert get(R/'diagnostic/verify.json')['spec']==sha(H/'ATTRIBUTION.md')
    for n,file,parent in [('plan','dev','train'),('inputs','config','plan'),('times','lock','inputs'),('pred','config','times'),('train','history','pre')]:
        assert get(R/n/(file+'.json'))[parent]==links[parent]
    data=dict(np.load(R/'inputs/data.npz'));y=labels(TEST,data)
    checks=[]
    for offset in [0,4]:
        take=(data['route']>=offset)&(data['route']<offset+4)
        sl={k:v[take] for k,v in data.items()};sl['route']=sl['route']-offset
        checks.append(audit.rebuild(sl,y[take],o.PATHS,CAL,TEST[offset:offset+4]))
    print('source',checks,flush=True)
    X=dict(np.load(R/'pred/raw.npz'));Z=dict(np.load(R/'pred/intervene.npz'))
    assert set(X)=={key(s,n,k) for s,n,k in keys()}
    raw=get(R/'times/lock.json');plan=get(R/'plan/dev.json')
    assert len(raw['us'])==len(X) and all(len(v)==31 and min(v)>0 for v in raw['us'].values())
    for s in SEEDS:
        batches=np.load(R/'pre'/f'{s}.npy')
        assert batches.shape==(160,32)
        assert np.all(np.diff(np.sort(batches,axis=1),axis=1)>0)
    # Re-evaluate all native test prefixes with the differentiable implementation.
    gap=0.
    with torch.no_grad():
        for s in SEEDS:
            for n in ARMS:
                model=net(s,n)
                for beg in range(0,len(y),512):
                    sl=slice(beg,beg+512);args=inputs(data,sl)
                    pred=model(*args,allsteps=True) if n in CUSTOM else forward(model,args)
                    for j,k in enumerate(steps(n)):
                        gap=max(gap,float(abs(pred[j].numpy()-X[key(s,n,k)][sl]).max()))
                assert gap<1.e-8,(n,s,gap)
            print('full test replay',s,gap,flush=True)
    for k in Z:
        if not k.endswith('trace'):X[k]=Z[k]
    def risk(P):
        return np.array([np.mean(np.sum(np.square(100*(P[data['route']==i]-y[data['route']==i])),axis=1))/3 for i in range(8)])
    risks={k:risk(P) for k,P in X.items()}
    for row in rows('curves.csv'):
        r=risks[row['id']]
        for n,t in zip(TEST,r):near(row[n],np.sqrt(t))
        near(row['cm'],np.sqrt(r.mean()))
    selections={}
    for row in rows('deployed.csv'):
        s=int(row['seed']);f=row['family'];B=float(row['budget'])
        opts=[key(s,n,k) for n in FAMS[f] for k in steps(n)]
        valid=sorted((k for k in opts if sorted(plan['us'][k])[5]<=B),key=lambda k:(plan['dev_cm'][k],sorted(plan['us'][k])[5],k))
        assert (valid[0] if valid else '')==row['dev']
        q=15 if row['rule']=='median' else 27
        best=next((k for k in valid if sorted(raw['us'][k])[q]<=B),'')
        assert best==row['id']
        selections[s,f,row['rule']+'_'+str(B)]=best
        if best:
            near(row['cm'],np.sqrt(risks[best].mean()))
            near(row['median'],sorted(raw['us'][best])[15]);near(row['p90'],sorted(raw['us'][best])[27])
    idx=np.random.default_rng(1222616).integers(0,8,size=(20000,8))
    weights=np.eye(8)[idx].mean(1)
    checks_count=0
    for row in rows('paired.csv'):
        s=int(row['seed']);f=row['ref'];sc=row['scope']
        if sc not in ['frozen','eight']:
            assert selections[s,f,sc]==row['other'] and selections[s,'Curve',sc]==row['ours']
        dif=risks[row['other']]-risks[row['ours']]
        for n,x in zip(TEST,dif):near(row[n],x)
        near(row['delta_cm2'],dif.mean());near(row['gain_pct'],100*dif.mean()/risks[row['other']].mean())
        lo,hi=np.quantile(weights@dif,[.025,.975])
        near(row['lo'],lo);near(row['hi'],hi)
        assert row['passed']==str(bool(lo>0 and min(np.delete(dif,i).mean() for i in range(8))>0))
        checks_count+=1
    for row in rows('interaction.csv'):
        s=int(row['seed'])
        d=lambda name:risks[f'{s}_{name}']
        interaction=d('clear')-d('original')-d('both')+d('raw')
        near(interaction.mean(),row['interaction_cm2'])
        lo,hi=np.quantile(weights@interaction,[.025,.975]);near(row['lo'],lo);near(row['hi'],hi)
    print('verified',len(y),checks_count,gap,flush=True)
    d=R/'audit';d.mkdir()
    write(d/'check.json',dict(links=links,code=sha(Path(__file__)),inputs=checks,windows=len(y),queries=y.size,all_native_max_m=gap,
          score_rows=len(raw['us']),choices=len(selections),paired=checks_count,utc=now()))
    seal(d)
if __name__=='__main__':main()
