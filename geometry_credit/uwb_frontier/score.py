from front import *
import csv,io
def calculate():
    guard()
    for sub in ['train','plan','inputs','pred']:verify(R/sub)
    a=dict(np.load(R/'inputs'/'data.npz'))
    targets=ref(a)
    preds=dict(np.load(R/'pred'/'predictions.npz'))
    tm=get(R/'pred'/'times.json')['us']
    plan=get(R/'plan'/'plan.json')
    rows={};contrasts=[];oracle=[];deploy=[]
    q={nm:np.percentile(z,[10,50,90]).tolist() for nm,z in tm.items()}
    def med(n):return q[n][1]
    err={n:np.mean((p-targets)**2,axis=1) for n,p in preds.items()}
    keys0=list(err)
    matrix=np.stack([err[k] for k in keys0])
    ix={n:j for j,n in enumerate(keys0)}
    rng=np.random.default_rng(1221920)
    boot=[]
    for j in range(6):
        route=a['route']==j
        timeindex=(a['time'][route,0]//5).astype(int)
        _,grp=np.unique(timeindex,return_inverse=True)
        m=int(grp.max())+1
        picks=rng.integers(0,m,size=(5000,m))
        freqs=np.stack([np.bincount(p,minlength=m) for p in picks])
        boot.append((route,grp,freqs))
    for name,mask in [('all',np.ones(len(targets),bool)),('high',a['group']==1),('low',a['group']==0)]:
        averages=[];vals=[];counts=[]
        for route,grp,freq in boot:
            use=mask[route]
            assert use.any()
            values=matrix[:,route][:,use]
            averages.append(values.mean(1))
            g=grp[use]
            Z=np.eye(freq.shape[1])[g]
            num=(values@Z)@freq.T
            den=Z.sum(0)@freq.T
            counts.append(int(use.sum()))
            vals.append(num/np.where(den>0,den,np.nan))
        mean=np.array(averages).mean(0)
        bs=np.array(vals).mean(0)
        def cm(k):return float(np.sqrt(mean[ix[k]])*100)
        for s,n,k in keys():
            tag=key(s,n,k);b=bs[ix[tag]]
            rows[f'{name}:{tag}']=dict(cm=cm(tag),us=med(tag),p10=q[tag][0],p90=q[tag][2],byroute=np.sqrt(np.array(averages)[:,ix[tag]]).tolist(),counts=counts,
                        ci=(100*np.sqrt(np.nanpercentile(b,[2.5,97.5]))).tolist())
        for s in SEEDS:
            for family,methods in FAMS.items():
                allnames=[key(s,n,k) for n in methods for k in steps(n)]
                for style,grid in [('target',TARGET),('budget',BUDGET)]:
                    for level in grid:
                        best=min((k for k in allnames if (cm(k) if style=='target' else med(k))<=level),
                                 key=(med if style=='target' else cm),default=None)
                        chosen=plan['choices'][f'{s}_{family}'][style][str(level)]
                        for table,tag in [(oracle,best),(deploy,chosen)]:
                            rec=dict(group=name,seed=s,family=family,type=style,limit=level,choice=tag,rmse_cm=cm(tag) if tag else None,
                                   us=med(tag) if tag else None,p10=q[tag][0] if tag else None,p90=q[tag][2] if tag else None,
                                   feasible=bool(tag and (cm(tag) if style=='target' else med(tag))<=level))
                            table.append(rec)
            def pair(what,b,c):
                if not b or not c:return
                delta=bs[ix[c]]-bs[ix[b]]
                contrasts.append(dict(group=name,seed=s,criterion=what,selected=b,reference=c,net=mean[ix[c]]-mean[ix[b]],
                    lo=np.nanpercentile(delta,2.5),hi=np.nanpercentile(delta,97.5),us_ratio=med(b)/med(c),finite=int(np.isfinite(delta).sum())))
            for f in PRIMARY[1:]:
                for style,grid in [('target',TARGET),('budget',BUDGET)]:
                    for level in grid:
                        tags=[plan['choices'][f'{s}_{z}'][style][str(level)] for z in ['Compact',f]]
                        pair(f'{style}:{level}',*tags)
            for k in range(1,9):
                for n in ['Free','SF','GN','SG','LM','NoProj','SN','Global','PC','Compact']:
                    pair('matched',key(s,'SC',k),key(s,n,k))
    d=R/'score';d.mkdir()
    write(d/'record.json',dict(pred=verify(R/'pred'),utc=now(),results=rows))
    for title,data in [('deployed',deploy),('oracle',oracle),('contrasts',contrasts)]:
        with (d/(title+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    np.savez(d/'per_window.npz',**err)
    seal(d)
    for tab in (deploy,oracle):
        for z in tab:
            if z['group']=='all' and z['family'] in PRIMARY and z['limit'] in (30,1.):
                print(z['choice'],z['type'],z['feasible'],z['rmse_cm'],z['us'])
if __name__=='__main__':calculate()
