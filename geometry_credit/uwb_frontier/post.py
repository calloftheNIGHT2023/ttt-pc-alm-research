from front import *
import csv,io
def merge(v):
    ans=[]
    for l,h in sorted(v):
        if ans and l<=ans[-1][1]+1e-12:ans[-1][1]=max(ans[-1][1],h)
        else:ans.append([l,h])
    return ans
def intersection(x,y):
    return merge([(max(a,c),min(b,d)) for a,b in x for c,d in y if max(a,c)<min(b,d)])
def report():
    guard()
    for j in ['verify','score','pred','plan']:verify(R/j)
    scores=get(R/'score'/'record.json')['results']
    sp=get(R/'pred'/'spectral.json')
    out={};cov={};rows=[];dev=get(R/'plan'/'plan.json')
    for group in ['all','low','high']:
        for budget in BUDGET:
            regs=[]
            for seed in SEEDS:
                b=sp['results'][f'{seed}_{group}']
                q=next((q for q in b['tables'] if q['budget']==budget),None)
                if not q:continue
                parts=merge([(lo,hi if hi is not None else 1.e100) for lo,hi in q['win'].values()])
                regs.append(parts)
                coeff=b['coeff'];tags={f:[key(seed,n,k) for n in FAMS[f] for k in steps(n) if scores[f'{group}:'+key(seed,n,k)]['us']<=budget] for f in PRIMARY}
                endpoints=sorted(set([0.,1.e6]+[x for r in parts for x in r]))
                for a,b0 in zip(endpoints,endpoints[1:]):
                    xi=(a+b0)/2
                    loss=lambda f:min(coeff[k][0]*xi+coeff[k][1] for k in tags[f])
                    assert (loss('Compact')<min(map(loss,PRIMARY[1:])))==any(l<xi<h for l,h in parts)
            if len(regs)==2:cov[f'{group}_{budget}']=intersection(*regs)
        for mode in ['time','error']:
            for which,fs in [('main',PRIMARY),('all',list(FAMS))]:
                for stress in [False,True]:
                    intervals=[]
                    for seed in SEEDS:
                        series={}
                        for fam in fs:
                            stat=('p90' if fam=='Compact' else 'p10') if stress else 'us'
                            pts=[scores[group+':'+key(seed,n,k)] for n in FAMS[fam] for k in steps(n)]
                            series[fam]=[(p[stat],p['cm']) if mode=='time' else (p['cm'],p[stat]) for p in pts]
                        lo,hi=(.25,4.) if mode=='time' else (25.,35.)
                        knots=sorted(set([lo,hi]+[x for pts in series.values() for x,y in pts if lo<x<hi]))
                        wins=[]
                        for a,b in zip(knots,knots[1:]):
                            opt={fam:min([y for x,y in pts if x<=a],default=np.inf) for fam,pts in series.items()}
                            if all(np.isfinite(list(opt.values()))) and opt['Compact']<min(opt[f] for f in fs[1:]):wins.append([a,b])
                        intervals.append(merge(wins))
                    out[f'{group}_{mode}_{which}_{stress}']=intersection(*intervals)
    a=dict(np.load(R/'inputs'/'data.npz'));p=dict(np.load(R/'score'/'per_window.npz'))
    rng=np.random.default_rng(1221920)
    blocks=[]
    for j in range(6):
        ids=np.flatnonzero(a['route']==j)
        t=a['time'][ids,0]//5
        idx=[ids[t==b] for b in np.unique(t)]
        blocks.append((idx,rng.choice(len(idx),size=(5000,len(idx)))))
    interaction={}
    for s in SEEDS:
        for k in [4,8]:
            e=p[key(s,'SN',k)]-p[key(s,'SC',k)]
            stats={}
            for group,mask in [('high',a['group']==1),('low',a['group']==0)]:
                aggs=[];mu=[]
                for idx,samples in blocks:
                    arr=[e[kk[mask[kk]]] for kk in idx]
                    mu.append(np.concatenate(arr).mean())
                    num=np.array([v.sum() for v in arr])[samples].sum(1)
                    den=np.array([len(v) for v in arr])[samples].sum(1)
                    aggs.append(num/np.where(den>0,den,np.nan))
                stats[group]=np.r_[np.mean(mu),np.mean(aggs,axis=0)]
            stats['interaction']=stats['high']-stats['low']
            interaction[f'{s}_{k}']={g:[z[0],*np.nanpercentile(z[1:],[2.5,97.5]),int(np.isfinite(z[1:]).sum())] for g,z in stats.items()}
    for tag,r in scores.items():
        group,s,n,k=tag.replace(':','_').split('_');nm=key(int(s),n,int(k))
        rows.append(dict(group=group,seed=s,method=n,steps=k,rmse=r['cm'],lo=r['ci'][0],hi=r['ci'][1],us=r['us'],p10=r['p10'],p90=r['p90'],
                    simd=dev['modes'][nm],devtime=np.median(dev['devtime'][nm]),devcm=dev['devcm'][nm],**{name:x*100 for name,x in zip(NAMES,r['byroute'])}))
    d=H/'evidence'
    hashes={j:verify(R/j) for j in ['build','pre','train','plan','inputs','pred','score','verify']}
    hashes.update(script=sha(H/'post.py'),post=sha(H/'POST.md'))
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    results=dict(hashes=hashes,intersections=out,spectral=cov,interaction=interaction)
    files={'curves.csv':b.getvalue().encode('utf8')}
    for j in ['score/deployed.csv','score/oracle.csv','score/contrasts.csv','pre/freeze.json','pre/checks.json','inputs/setup.json','pred/times.json','pred/spectral.json','verify/checks.json','plan/plan.json']:
        files[j.replace('/','_')]=(R/j).read_bytes()
    if not d.exists():
        d.mkdir()
        for f,v in files.items():
            with (d/f).open('xb') as fp:fp.write(v)
        write(d/'summary.json',results);seal(d)
    else:
        verify(d);assert results==get(d/'summary.json')
        for f,v in files.items():assert v==(d/f).read_bytes()
    print(out,interaction,{k:v for k,v in cov.items() if k.endswith('_1.0')},verify(d))
if __name__=='__main__':report()
