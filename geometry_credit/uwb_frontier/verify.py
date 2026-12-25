from engine import *
import csv
def loadraw(n):
    with csvpath(n).open() as f:
        return np.asarray([[float(row[k]) for k in ('time_s','to_id','range','tag_pos_x','tag_pos_y','tag_pos_z','gt_range')] for row in csv.DictReader(f) if int(float(row['from_id']))==2])
def rebuild(a):
    V={};b={}
    for s in [1,2]:
        t=loadraw(CA[s])
        for i in np.unique(t[:,1]):
            B0=t[t[:,1]==i];x=B0[:,3:6];d=B0[:,6]
            val=(x*x).sum(1)-d*d
            V[s,i]=np.linalg.pinv(2*(x-x.mean(0)))@(val-val.mean())
            b[s,i]=np.median(B0[:,2]-d)
    y=[];gap=0.;err=0.
    for j,n in enumerate(NAMES):
        s=int(n[-1])
        z=loadraw(n);p=0;last=-1;sel=[]
        for t in np.arange(0,z[-1,0]-.1,.1):
            while p<len(z) and z[p,0]<t:p+=1
            v=z[p:p+8]
            if len(set(v[:,1]))==8 and v[-1,0]-v[0,0]<.06 and p>last:
                sel.append(np.arange(p,p+8));last=p+7
        ii=np.stack(sel);rows=z[ii];keep=a['route']==j
        assert np.array_equal(ii,a['row'][keep]) and np.unique(ii).size==ii.size
        assert np.array_equal(rows[:,:,1],a['ids'][keep]) and np.array_equal(rows[:,:,0],a['time'][keep])
        st=np.array([[V[s,j] for j in row[:,1]] for row in rows])
        r=np.array([[max(.05,v[2]-b[s,v[1]]) for v in row[:5]] for row in rows])
        gap=max(gap,abs(st[:,:5]-a['A'][keep]).max(),abs(st[:,5:]-a['Q'][keep]).max(),abs(r-a['Y'][keep]).max())
        err=max(err,abs(np.linalg.norm(st-rows[:,:,3:6],axis=-1)-rows[:,:,6]).max())
        y.append(rows[:,5:,6])
    assert max(gap,err)<1e-7
    return np.concatenate(y),float(gap),float(err)
@torch.no_grad()
def verify_all():
    guard()
    stages=['build','pre','train','plan','inputs','pred','score']
    hs={d:verify(R/d) for d in stages}
    dates=[get(R/d/'manifest.json')['utc'] for d in stages]
    assert dates==sorted(dates)
    for d,f,q in [('train','fit','pre'),('plan','plan','train'),('inputs','setup','plan'),('pred','times','inputs'),('score','record','pred')]:
        assert get(R/d/(f+'.json'))[q]==hs[q]
    plan=get(R/'plan'/'plan.json')
    a=dict(np.load(R/'inputs'/'data.npz'))
    p=dict(np.load(R/'pred'/'predictions.npz'))
    y,gap,geo=rebuild(a)
    print('rebuilt',len(y),gap,geo,flush=True)
    times=get(R/'pred'/'times.json')['us']
    rec=get(R/'score'/'record.json')['results']
    per=dict(np.load(R/'score'/'per_window.npz'))
    rng=np.random.default_rng(1221920);splits=[]
    for j in range(6):
        keep=np.where(a['route']==j)[0];b=np.floor(a['time'][keep,0]/5)
        blocks=[keep[b==t] for t in np.unique(b)]
        q=rng.choice(len(blocks),size=(5000,len(blocks)))
        splits.append((keep,blocks,q))
    forward_gap=pointwise=staterr=0.
    for s in SEEDS:
        for n in TYPES:
            m=getmodel(n,s)
            torchpred=np.concatenate([forward(m,inputs(a,slice(i,i+256))).numpy() for i in range(0,len(y),256)],axis=1)
            for k in steps(n):
                z=key(s,n,k)
                assert len(times[z])==31
                forward_gap=max(forward_gap,float(abs(torchpred[k-1]-p[z]).max()))
                e=np.sum(np.square(p[z]-y),1)/3
                pointwise=max(pointwise,float(abs(e-per[z]).max()))
                for g in ['all','high','low']:
                    mask=np.ones(len(e),bool) if g=='all' else (a['group']==int(g=='high'))
                    r=rec[g+':'+z]
                    vals=np.array([np.mean(e[ix[mask[ix]]]) for ix,_,_ in splits])
                    staterr=max(staterr,abs(np.sqrt(vals.mean())*100-r['cm']),abs(np.median(times[z])-r['us']))
    assert forward_gap<1e-7 and max(pointwise,staterr)<1e-10
    print('prediction',forward_gap,pointwise,staterr,flush=True)
    cnt=0
    for typ in ['oracle','deployed']:
        with (R/'score'/(typ+'.csv')).open() as f:
            for row in csv.DictReader(f):
                fam=FAMS[row['family']];s=int(row['seed']);g=row['group'];l=float(row['limit'])
                names=[key(s,n,k) for n in fam for k in steps(n)]
                perf=lambda z: rec[g+':'+z]['cm'] if typ=='oracle' else plan['devcm'][z]
                cost=lambda z: np.median((times if typ=='oracle' else plan['devtime'])[z])
                criterion,second=(perf,cost) if row['type']=='target' else (cost,perf)
                ok=sorted([nm for nm in names if criterion(nm)<=l],key=second)
                assert (ok[0] if len(ok) else '')==row['choice']
                if ok:
                    found=rec[g+':'+ok[0]]
                    assert float(row['rmse_cm'])==found['cm'] and float(row['us'])==found['us']
                cnt+=1
    cierr=0.;tested=0
    with (R/'score'/'contrasts.csv').open() as f:
        for row in csv.DictReader(f):
            if row['group']!='all' or row['criterion'] not in ['target:30','budget:1.0']:continue
            e=per[row['reference']]-per[row['selected']]
            vals=[]
            for _,blocks,q in splits:
                num=np.array([e[b].sum() for b in blocks])
                den=np.array([len(b) for b in blocks])
                vals.append(num[q].sum(1)/den[q].sum(1))
            ci=np.percentile(np.mean(vals,axis=0),[2.5,97.5])
            cierr=max(cierr,max(abs(ci-np.array([float(row['lo']),float(row['hi'])]))))
            tested+=1
    assert cierr<1.e-10
    return dict(stages=hs,script=sha(Path(__file__)),n=len(y),routes=np.bincount(a['route']).tolist(),ref_gap=geo,inputs_gap=gap,
           forward_gap=forward_gap,scores_gap=staterr,window_gap=pointwise,choices=cnt,ci_gap=cierr,ci_tested=tested,predictions=len(y)*len(p)*3)
if __name__=='__main__':
    rec=verify_all()
    d=R/'verify'
    if d.exists():verify(d);assert get(d/'checks.json')==rec
    else:d.mkdir();write(d/'checks.json',rec);seal(d)
    print(rec)
