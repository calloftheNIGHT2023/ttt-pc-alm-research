from ratings import *
def panel(c,x,y):
    # one row per context then one row per user
    starts=np.r_[0,c.cumsum()[:-1]]
    def ave(z):
        m=np.add.reduceat(z,starts,axis=-1)/c
        return m.reshape(z.shape[:-1]+(-1,8)).mean(-1)
    err=y-x
    return ave(err**2),ave(abs(err)),ave
def score():
    frozen()
    for q in ['train','out','support','bench']:verify(R/q)
    with np.load(R/'support'/'context.npz') as f:
        u,q,n,s=f['usr'],f['q'],f['n'],f['s']
    raw=data()
    y=raw[np.repeat(u,n),q]
    assert y.min()>=1 and set(u)==set(groups()[2])
    md=get(R/'bench'/'times.json')['per_episode_us']
    boot=np.random.default_rng(1219420).integers(0,303,(5000,303))
    score={};per={}
    def summary(a):
        vals=a[boot].mean(1)
        return [float(a.mean()),*np.quantile(vals,[.025,.975]).tolist()]
    for seed in S:
        def read(a):
            with np.load(R/'out'/f'{a}_{seed}.npz') as f:return f['score'].astype('d')
        p=read('PC')
        pc,_,avg=panel(n,p,y)
        assert np.array_equal(p[0],read('Cut')[0]) and np.array_equal(p[0],read('Recalc')[0])
        for a in ARMS:
            key=f'{a}_{seed}'
            x=read(a)
            mse,mae,_=panel(n,x,y)
            per[key]=np.stack([mse,mae])
            xx=x[2];d=p[2]-xx
            align=2*avg(d*(y-xx));energy=avg(d*d)
            assert np.max(abs(align-energy-(mse[2]-pc[2])))<1e-12
            # Per-user,context orthogonalization wrt {1,b}. Constant context if no variance.
            ix=np.r_[0,np.cumsum(n)[:-1]]
            mean=lambda z:np.repeat(np.add.reduceat(z,ix)/n,n)
            z=xx-mean(xx)
            dd=d-mean(d)
            den=mean(z*z)
            beta=np.divide(mean(z*dd),den,out=np.zeros_like(d),where=den>1e-20)
            perp=dd-z*beta
            net=avg(2*perp*(y-xx)-perp**2)
            fit=[j for j,k in enumerate(K) if md.get(a+':'+str(k),np.inf)<=md['PC:4']]
            j=fit[-1] if fit else None
            t=dict(mse=mse.mean(-1).tolist(),rmse=np.sqrt(mse.mean(-1)).tolist(),mae=mae.mean(-1).tolist(),
                   diff=[summary(mse[i]-pc[i]) for i in range(4)],wins=int((mse[2]>pc[2]).sum()),
                   align=align.mean(),energy=energy.mean(),perp_energy=avg(perp*perp).mean(),perp_net=summary(net),
                   feasible=None if j is None else dict(k=K[j],mse=mse[j].mean(),diff=summary(mse[j]-pc[2])))
            score[key]=t
            print(seed,a,' '.join('%.7f'%m for m in t['mse']),'delta CI(1e-5)',np.round(1e5*np.array(t['diff'][2]),3),'perp',np.round(1e5*np.array(t['perp_net']),3))
    d=R/'analysis';d.mkdir()
    np.savez(d/'per_user.npz',**per)
    write(d/'scores.json',score)
    write(d/'status.json',dict(utc=now(),script=sha(Path(__file__)),out=verify(R/'out'),timing=verify(R/'bench')))
    seal(d)
if __name__=='__main__':score()
