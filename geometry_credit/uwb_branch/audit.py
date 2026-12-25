from replay import *
import csv
def raw(name):
    with file(name).open() as f:
        return np.array([[float(r[k]) for k in ('time_s','to_id','range','tag_pos_x','tag_pos_y','tag_pos_z','gt_range')] for r in csv.DictReader(f)])
def verify_inputs():
    cal=raw(CAL)
    st=dict(np.load(R/'input'/'stations.npz'))
    V=st['V'];bias=st['b']
    err=0.;maxgeo={}
    for i in [4,5,6,7,9,10,11,12]:
        x=cal[cal[:,1]==i]
        assert abs(np.median(x[:,2]-x[:,6])-bias[i])<1e-12
        assert np.max(abs(np.linalg.norm(x[:,3:6]-V[i],axis=1)-x[:,6]))<1e-9
    for names,src in [(TRAIN,R/'input'/'train.npz'),(TEST,R/'contexts'/'support.npz')]:
        a=dict(np.load(src));xx=[];yy=[];m=0
        for j,name in enumerate(names):
            r=raw(name)
            g=np.where(a['code']==j)[0]
            assert len(g)>0
            result=[];last=-1
            for point in np.arange(0,r[-1,0]-.1,.1):
                start=int(np.searchsorted(r[:,0],point))
                z=r[start:start+8]
                if start>last and len(set(z[:,1]))==8 and z[7,0]-z[0,0]<.06:
                    result.append(list(range(start,start+8)));last=start+7
            ix=np.array(result)
            assert np.array_equal(ix,a['rows'][g]) and len(np.unique(ix))==ix.size
            ids=r[ix,1].astype(int)
            assert np.array_equal(ids,a['ids'][g])
            assert np.array_equal(V[ids[:,:5]],a['A'][g]) and np.array_equal(V[ids[:,5:]],a['Q'][g])
            assert np.allclose(np.maximum(.05,r[ix[:,:5],2]-bias[ids[:,:5]]),a['Y'][g],rtol=0,atol=1e-13)
            xx.append(r[ix[:,4],3:6]);yy.append(r[ix[:,5:],6]);m+=len(g)
            delta=abs(np.linalg.norm(r[:,3:6]-V[r[:,1].astype(int)],axis=1)-r[:,6])
            maxgeo[name]=float(delta.max())
            if names==TRAIN:assert np.array_equal(a['label'][g],yy[-1])
        if names==TRAIN:
            for seed in SEEDS:
                rng=np.random.default_rng(seed)
                assert np.array_equal(np.load(R/'input'/f'{seed}.npy'),np.stack([rng.choice(m,32,replace=False) for _ in range(160)]))
        else:assert 'label' not in a
    return a,np.concatenate(xx),np.concatenate(yy),maxgeo
def check():
    lock()
    stages=['input','pre','train','contexts','pred','timing','scores']
    h={k:verify(R/k) for k in stages}
    t=[get(R/k/'manifest.json')['utc'] for k in stages]
    assert t==sorted(t)
    for s,f,n in [('train','status','pre'),('contexts','start','train'),('pred','status','contexts'),('timing','times','train'),('scores','status','pred'),('scores','status','timing')]:
        assert get(R/s/(f+'.json'))[n]==h[n]
    a,x,y,gerror=verify_inputs()
    print('geometry check',gerror,flush=True)
    mean=lambda z:float(np.mean([np.mean(z[a['code']==j]) for j in range(4)]))
    A=a['A'];Q=a['Q'];Y=a['Y']
    n=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,1]);n/=np.linalg.norm(n,axis=1)[:,None]
    side=lambda p:np.einsum('ni,ni->n',p-A[:,0],n)
    true=side(x)
    mirror=x-2*true[:,None]*n
    distances=lambda p,r:np.linalg.norm(p[:,None]-r,axis=-1)
    z=distances(x,A[:,3:])
    good=(((z-distances(mirror,A[:,3:]))**2).sum(1)>4*((Y[:,3:]-z)**2).sum(1))&(((distances(x,Q)-distances(mirror,Q))**2).mean(1)>=.25**2)
    rawscore=dict(np.load(R/'scores'/'windows.npz'));metrics=get(R/'scores'/'measures.json')
    assert np.array_equal(good,rawscore['mask'])
    hist=get(R/'train'/'hist.json')
    groups=[];rng=np.random.default_rng(1219620)
    for j in range(4):
        route=np.flatnonzero(a['code']==j)
        blocks=[np.where((a['time'][route,0]//5)==t)[0] for t in np.unique(a['time'][route,0]//5)]
        resample=rng.choice(len(blocks),size=(5000,len(blocks)))
        freq=np.stack([np.bincount(k,minlength=len(blocks)) for k in resample])
        groups.append((route,blocks,freq))
    audit={};paths={};parts={};worst=0.;cierror=0.;maxfwd=0.
    probe=[s[i] for s,_,_ in groups for i in [0,len(s)//2,-1]]
    for seed in SEEDS:
        for method in ARMS:
            key=f'{method}_{seed}'
            with np.load(R/'pred'/f'{key}.npz') as f:p=f['p'];w=f['w']
            if method=='PC':ref=p
            if method in ['Cut','Zero']:assert np.array_equal(ref[0],p[0])
            if method in ['Vector','Copy']:assert np.max(abs(p-ref))<1e-8
            spot=[]
            for i in probe:
                pred,loc,seq=run(A[i],Y[i],Q[i],method,seed,hist,paths.get(i) if method in ['Cut','Zero'] else None)
                if method=='PC':paths[i]=seq
                spot.append(max(abs(pred-p[:,i]).max(),abs(loc-w[:,i]).max()))
            audit[key]=float(max(spot));maxfwd=max(maxfwd,max(spot))
            for k in range(4):
                sq=np.sum((p[k]-y)**2,axis=1)/3
                wrong=(side(w[k])>0)!=(true>0)
                m=np.stack([sq,abs(p[k]-y).sum(1)/3,np.sqrt(((w[k]-x)**2).sum(-1)),wrong])
                worst=max(worst,abs(m-rawscore[key][:,k]).max())
                d=sq-((ref[k]-y)**2).mean(1)
                vals=[]
                for route,blocks,freq in groups:
                    total=[d[route[u]].sum() for u in blocks]
                    vals.append((freq@total)/(freq@np.array(list(map(len,blocks)))))
                ci=[mean(d),*np.percentile(np.mean(vals,axis=0),[2.5,97.5])]
                row=metrics[key]['rows'][k]
                cierror=max(cierror,abs(np.array(ci)-row['diff']).max(),abs(mean(sq)-row['mse']))
                if k==2:
                    if method=='PC':pwrong=wrong.copy()
                    same=wrong==pwrong
                    net=lambda mask:mean(d*mask)
                    tail=np.zeros_like(wrong)
                    mx=np.maximum(sq,sq-d)
                    for route,_,_ in groups:
                        tail[route[np.argsort(mx[route])[-int(np.ceil(.01*len(route))):]]]=True
                    parts[key]=dict(same=net(same),both_right=net(same&~wrong),both_wrong=net(same&wrong),fix=net(wrong&~pwrong),breaks=net(pwrong&~wrong),
                        fix_rate=mean(wrong&~pwrong),break_rate=mean(pwrong&~wrong),win=mean(d>0),top_one_pct=net(tail),net=mean(d),
                        quantile_cm=[float(np.mean([np.percentile(abs(p[k,g]-y[g]),v) for g,_,_ in groups]))*100 for v in [50,90,99]])
                    assert abs(net(same)+net(wrong&~pwrong)+net(pwrong&~wrong)-mean(d))<1e-10
    print('worst',worst,cierror,maxfwd,sorted(audit.items(),key=lambda k:k[1])[-4:])
    assert worst<1e-11 and cierror<1e-10 and maxfwd<1e-8
    return dict(stages=h,script=sha(H/'audit.py'),replay=sha(H/'replay.py'),plan=sha(H/'ACCOUNT.md'),max_geometry=gerror,
                pointwise=worst,ci=cierror,max_replay=maxfwd,replayed=audit,components=parts)
if __name__=='__main__':
    rec=check()
    d=R/'audit'
    if d.exists():verify(d);assert get(d/'audit.json')==rec
    else:d.mkdir();write(d/'audit.json',rec);seal(d)
    print(verify(d))
