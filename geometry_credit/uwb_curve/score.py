from measure import INTER
from curve import *
def run():
    guard()
    links={n:verify(R/n) for n in 'freeze build pre train plan inputs times pred'.split()}
    a=dict(np.load(R/'inputs/data.npz'))
    pred=dict(np.load(R/'pred/raw.npz'));inter=dict(np.load(R/'pred/intervene.npz'))
    lock=get(R/'times/lock.json');tm=lock['us']
    y=labels(TEST,a)
    idx=[np.flatnonzero(a['route']==i) for i in range(8)]
    def routes(v):return np.array([v[j].mean() for j in idx])
    risks={k:routes((z-y)**2)*1.e4 for k,z in pred.items()}
    for j in SEEDS:
        for alt in INTER:
            k=f'{j}_{alt}'
            risks[k]=routes((inter[k]-y)**2)*1.e4
    cur=[];depl=[];pair=[];drift=[];terms=[];interactions=[]
    resamp=np.random.default_rng(1222616).integers(0,8,size=(20000,8))
    def compare(s,scope,method,other,ours):
        if not (ours and other):return
        v=risks[other]-risks[ours]
        lo,hi=np.percentile(v[resamp].mean(1),[2.5,97.5])
        drop=(v.sum()-v)/7
        pair.append(dict(seed=s,scope=scope,ref=method,other=other,ours=ours,
                delta_cm2=v.mean(),lo=lo,hi=hi,gain_pct=100*v.mean()/risks[other].mean(),
                drop_min=drop.min(),drop_max=drop.max(),wins=int((v>0).sum()),passed=bool(lo>0 and drop.min()>0),
                **dict(zip(TEST,v))))
    for k in pred:
        cur.append(dict(id=k,median=np.median(tm[k]),p90=np.percentile(tm[k],90),cm=np.sqrt(risks[k].mean()),**dict(zip(TEST,np.sqrt(risks[k])))))
    for rec in lock['choices']:
        s=rec['seed'];B=rec['budget'];f=rec['family']
        basecase=next(r for r in lock['choices'] if r['seed']==s and r['family']=='Curve' and r['budget']==B)
        for rule in ['median','tail']:
            name=rec[rule]
            depl.append(dict(seed=s,family=f,budget=B,rule=rule,dev=rec['dev'],id=name,
                median=np.median(tm[name]) if name else '',p90=np.percentile(tm[name],90) if name else '',
                cm=np.sqrt(risks[name].mean()) if name else ''))
            if f!='Curve':compare(s,f'{rule}_{B}',f,name,basecase[rule])
    for s in SEEDS:
        for n in ARMS[1:]:
            if 8 in steps(n):compare(s,'eight',n,key(s,n,8),key(s,'Curve',8))
        for k,d in enumerate(inter[f'{s}_trace']):
            drift.append(dict(seed=s,k=k+1,past_rms_cm=100*np.sqrt(routes(d[:,0]).mean()),snapshot_rms_cm=100*np.sqrt(routes(d[:,1]).mean())))
        for alt in INTER[1:]:
            k=f'{s}_{alt}';orig=f'{s}_original'
            compare(s,'frozen',alt,k,orig)
            J=inter[k]-inter[orig]
            align=routes(2*(inter[k]-y)*J)*1.e4;cost=routes(J*J)*1.e4
            assert abs(align-cost-risks[k]+risks[orig]).max()<1.e-9
            terms.append(dict(seed=s,cut=alt,original_cm=np.sqrt(risks[orig].mean()),alternative_cm=np.sqrt(risks[k].mean()),shift_rms_cm=np.sqrt(cost.mean()),alignment_cm2=align.mean(),cost_cm2=cost.mean(),gain_cm2=(align-cost).mean()))
    for s in SEEDS:
        # Paired difference in the value of retaining memory.
        a0=risks[f'{s}_clear']-risks[f'{s}_original']
        a1=risks[f'{s}_both']-risks[f'{s}_raw']
        def contrast(sc,d0,d1):
            v=d0-d1;lo,hi=np.percentile(v[resamp].mean(1),[2.5,97.5])
            drop=(v.sum()-v)/7
            interactions.append(dict(seed=s,scope=sc,corrected_history_cm2=d0.mean(),raw_history_cm2=d1.mean(),
              interaction_cm2=v.mean(),lo=lo,hi=hi,drop_min=drop.min(),wins=int((v>0).sum()),**dict(zip(TEST,v))))
        contrast('frozen',a0,a1)
        # Compare raw and corrected histories only under identical trained coefficients.
    d=R/'score';d.mkdir()
    for tag,val in zip(['curves','deployed','paired','state','terms'],[cur,depl,pair,drift,terms]):
        tab(d/(tag+'.csv'),val)
    tab(d/'interaction.csv',interactions)
    write(d/'summary.json',dict(stages=links,code=sha(Path(__file__)),routes=TEST,counts=list(map(len,idx)),utc=now()))
    seal(d)
    for r in pair:
        if r['scope'] in ['median_1.5','frozen']:
            print(r['seed'],r['ref'], *(round(r[j],3) for j in ['gain_pct','lo','hi','drop_min']),r['wins'])
if __name__=='__main__':run()
