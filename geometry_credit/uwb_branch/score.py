from solver import *
def evidence(a,x):
    A=a['A'];Q=a['Q'];y=a['Y']
    w,n,h=start(*inputs(a)[:2])
    w,n,h=w.numpy(),n.numpy(),h.numpy()
    length=lambda z:np.linalg.norm(z,axis=-1)
    side=lambda p:((p-A[:,0])*n).sum(-1)
    mirror=x-2*side(x)[:,None]*n
    dist=lambda p,anc:length(p[:,None]-anc)
    true=dist(x,A[:,3:])
    sep=length(true-dist(mirror,A[:,3:]))
    noise=length(y[:,3:]-true)
    dq=np.sqrt(((dist(x,Q)-dist(mirror,Q))**2).mean(-1))
    good=(sep>2*noise)&(dq>=.25)
    plus,minus=w[:,0],w[:,1]
    e=lambda p:((dist(p,A[:,3:])-y[:,3:])**2).mean(-1)
    pick=e(plus)<e(minus)
    correct=(pick==(side(x)>0))
    residual=((true-y[:,3:])**2).sum(-1)
    assert np.all(((dist(mirror,A[:,3:])-y[:,3:])**2).sum(-1)[good]>residual[good])
    return good,n,side(x)>0,dict(positive=h[:,0]>0,height=abs(side(x)),good=good,separation=sep,query_gap=dq,
            actual_pair_correct=correct,perfect_pair_correct=(e(x)<e(mirror)),motionwindow=a['time'][:,7]-a['time'][:,0])
def bootplan(a):
    rng=np.random.default_rng(1219620)
    plan=[]
    for j in range(4):
        ix=np.where(a['code']==j)[0]
        t=np.floor(a['time'][ix,0]/5).astype(int)
        uni,l=np.unique(t,return_inverse=True)
        count=np.bincount(l)
        sample=rng.integers(0,len(uni),(5000,len(uni)))
        plan.append((ix,l,sample,count))
    return plan
def estimate(z,plan):
    total=[];means=[]
    for ix,l,s,c in plan:
        agg=np.bincount(l,weights=z[ix])
        total.append(agg[s].sum(1)/c[s].sum(1))
        means.append(z[ix].mean())
    return [float(np.mean(means)),*np.quantile(np.mean(total,0),[.025,.975]).tolist()]
def score():
    lock()
    for d in ['contexts','pred','timing']:verify(R/d)
    a=dict(np.load(R/'contexts'/'support.npz'))
    x,y=truth(a)
    good,n,flag,info=evidence(a,x)
    plan=bootplan(a)
    def separate(z,mask=None):
        if mask is None:mask=np.ones(len(x),bool)
        return [float(z[(a['code']==j)&mask].mean()) for j in range(4)]
    def avg(z,mask=None):return float(np.mean(separate(z,mask)))
    desc={k:dict(value=avg(z),routes=separate(z)) for k,z in info.items()}
    desc['actual_on_good']=dict(value=avg(info['actual_pair_correct'],good),routes=separate(info['actual_pair_correct'],good))
    desc['counts']=[len(q[0]) for q in plan]
    desc['good_counts']=[int(good[q[0]].sum()) for q in plan]
    desc['blocks']=[len(q[-1]) for q in plan]
    print(desc)
    times=get(R/'timing'/'times.json')['us']
    tab={};entries={}
    for seed in SEEDS:
        for name in ARMS:
            key=f'{name}_{seed}'
            with np.load(R/'pred'/f'{key}.npz') as f:p=f['p'];loc=f['w']
            if name=='PC':pc=p.copy()
            mse=((y-p)**2).mean(-1)
            dm=mse-((pc-y)**2).mean(-1)
            err=(((loc-a['A'][:,0])*n).sum(-1)>0)!=flag
            mae=abs(y-p).mean(-1)
            pos=np.linalg.norm(loc-x,axis=-1)
            entries[key]=np.stack([mse,mae,pos,err])
            out=[]
            for i,k in enumerate(K):
                e=estimate(dm[i],plan)
                out.append(dict(k=k,mse=avg(mse[i]),rmse=avg(mse[i])**.5,mae=avg(mae[i]),position=avg(pos[i]),
                    wrong=avg(err[i]),good_wrong=avg(err[i],good),good_mse=avg(mse[i],good),good_delta=avg(dm[i],good),
                    route_mse=separate(mse[i]),route_delta=separate(dm[i]),diff=e))
            change=pc[2]-p[2]
            align=avg((2*change*(y-p[2])).mean(-1))
            power=avg((change**2).mean(-1))
            assert abs(align-power-out[2]['diff'][0])<1e-10
            within=[i for i,k in enumerate(K) if times.get(f'{name}_{k}',np.inf)<=times['PC_4']]
            ix=within[-1] if within else None
            tab[key]=dict(rows=out,align=align,power=power,feasible=None if ix is None else K[ix],max_vs_pc=float(abs(p-pc).max()))
            print(key,round(out[2]['rmse'],6),np.round(out[2]['diff'],8),round(out[2]['good_wrong'],5))
    d=R/'scores';d.mkdir()
    np.savez(d/'windows.npz',**entries,mask=good)
    write(d/'measures.json',tab)
    write(d/'geometry.json',desc)
    write(d/'status.json',dict(utc=now(),pred=verify(R/'pred'),timing=verify(R/'timing')))
    seal(d)
if __name__=='__main__':score()
