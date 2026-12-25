from common import *
import csv
def parse(n):
    with csvpath(n).open() as f:
        q=csv.DictReader(f)
        return np.asarray([[float(row[k]) for k in ('time_s','to_id','range','tag_pos_x','tag_pos_y','tag_pos_z','gt_range')] for row in q if int(float(row['from_id']))==1])
def rebuild(a):
    pts={};offs={};truth=[];gaps=[]
    for s,name in CA.items():
        arr=parse(name)
        for k in np.unique(arr[:,1]):
            sub=arr[arr[:,1]==k];w=sub[:,3:6];d=sub[:,6];z=(w*w).sum(1)-d*d
            pts[s,k]=np.linalg.pinv(2*(w-w.mean(0)))@(z-z.mean())
            offs[s,k]=np.median(sub[:,2]-d)
    counts=[];geometry=[]
    for j,name in enumerate(ROUTES):
        r=parse(name);sel=[];s=int(name[-1]);i=0;end=-1
        for t in np.arange(0,r[-1,0]-.1,.1):
            while i<len(r) and r[i,0]<t:i+=1
            b=r[i:i+8]
            if len(b)<8:break
            if i<=end or len(set(b[:,1]))<8 or b[-1,0]-b[0,0]>=.06:continue
            sel.append(np.arange(i,i+8));end=i+7
        ids=np.flatnonzero(a['route']==j);ii=np.vstack(sel)
        assert len(ii)==len(ids) and np.array_equal(a['row'][ids],ii) and np.array_equal(a['time'][ids],r[ii,0])
        rows=r[ii]
        A=np.array([[pts[s,k] for k in z] for z in rows[:,:,1]])
        Y=np.array([[max(.05,v[2]-offs[s,v[1]]) for v in z[:5]] for z in rows])
        gaps.append(float(max(abs(A[:,:5]-a['A'][ids]).max(),abs(A[:,5:]-a['Q'][ids]).max(),abs(Y-a['Y'][ids]).max())))
        geometry.append(float(abs(np.sqrt(np.square(rows[:,:,3:6]-A).sum(-1))-rows[:,:,6]).max()))
        truth.append(rows[:,5:,6])
        counts.append(len(ii))
    assert max(gaps)<1e-7 and max(geometry)<1e-7,(gaps,geometry)
    return np.concatenate(truth),dict(counts=counts,geometry=geometry,gaps=gaps)
@torch.no_grad()
def check():
    freeze()
    stages=['pre','train','bench','support','pred','scores']
    hs={k:verify(R/k) for k in stages}
    t=[get(R/k/'manifest.json')['utc'] for k in stages];assert sorted(t)==t
    analysis=get(R/'scores'/'results.json');timing=get(R/'bench'/'bench.json')
    assert analysis['pred']==hs['pred'] and timing['train']==hs['train']
    assert get(R/'support'/'meta.json')['bench']==hs['bench']
    assert get(R/'pred'/'meta.json')['support']==hs['support']
    assert get(R/'train'/'training.json')['pre']==hs['pre']
    a=dict(np.load(R/'support'/'support.npz'))
    assert 'label' not in a
    y,metadata=rebuild(a)
    print('source',metadata,flush=True)
    route=[];rng=np.random.default_rng(1221020)
    for i in range(8):
        idx=np.flatnonzero(a['route']==i)
        seconds=np.floor(a['time'][idx,0]/5.)
        blocks=[idx[seconds==j] for j in np.unique(seconds)]
        num=len(blocks)
        freq=np.array([np.bincount(s,minlength=num) for s in rng.choice(num,size=(5000,num))])
        route.append((idx,blocks,freq))
    per=dict(np.load(R/'scores'/'per_window.npz'));vals={};dif=0.;cierr=0.;serr=0.;pred_err={}
    for seed in SEEDS:
        for n in METHODS:
            tag=f'{n}_{seed}'
            model_t=model(n,seed);p=np.load(R/'pred'/f'{tag}.npy')
            pt=np.concatenate([output(model_t,inputs(a,slice(i,i+256))).numpy() for i in range(0,len(y),256)],axis=1)
            err=abs(pt-p).max()
            assert err<1.e-7,(tag,err)
            pred_err[tag]=err
            sq=np.square(p-y).sum(2)/3
            dif=max(dif,np.max(abs(sq-per[tag])))
            for ix,k in enumerate(K):
                row=analysis['rows'][tag]['rows'][ix]
                roots=[np.mean(sq[ix,grp[0]]) for grp in route]
                serr=max(serr,np.max(abs(np.array(roots)-row['route_mse'])),abs(np.mean(roots)**.5-row['rmse']))
                us=timing['raw'][f'{tag}_{k}']
                assert len(us)==41 and np.median(us)==row['us']
            boot=[]
            for idx,blk,freq in route:
                boot.append((freq@np.array([sq[2,x].sum() for x in blk]))/(freq@np.array([len(x) for x in blk])))
            vals[n]=np.mean(boot,axis=0)
        for ref in ['Compact','Transfer','PC']:
            for n in METHODS:
                b=analysis['pairs'][f'{ref}_vs_{n}_{seed}']
                for name,arr in [('diff',vals[n]-vals[ref]),('relative',vals[ref]/vals[n]-1)]:
                    cierr=max(cierr,abs(np.quantile(arr,[.025,.975])-np.array(b[name][1:])).max())
    print('max',max(pred_err.values()),dif,serr,cierr,flush=True)
    assert max(dif,serr,cierr)<1.e-10
    return dict(hashes=hs,inputs=metadata,script=sha(Path(__file__)),pred_error=pred_err,window_error=dif,score_error=serr,ci_error=cierr,
          predictions=int(len(METHODS)*len(SEEDS)*len(K)*y.size))
if __name__=='__main__':
    rec=check()
    d=R/'verify'
    if d.exists():verify(d);assert get(d/'review.json')==rec
    else:d.mkdir();write(d/'review.json',rec);seal(d)
    print(verify(d))
