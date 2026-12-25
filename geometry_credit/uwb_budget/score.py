from common import *
def measure():
    freeze();verify(R/'bench');verify(R/'support');verify(R/'pred')
    a=dict(np.load(R/'support'/'support.npz'));y=labels(a)
    rng=np.random.default_rng(1221020)
    times=get(R/'bench'/'bench.json')['us']
    plan=[]
    for j in range(len(ROUTES)):
        ix=np.flatnonzero(a['route']==j)
        v,l=np.unique((a['time'][ix,0]//5).astype(int),return_inverse=True)
        picks=rng.integers(0,len(v),(5000,len(v)))
        plan.append((ix,l,picks,np.bincount(l)))
    def stats(sq):
        routes=[];rep=[]
        for ix,l,p,c in plan:
            routes.append(sq[ix].mean())
            total=np.bincount(l,weights=sq[ix])
            rep.append(total[p].sum(1)/c[p].sum(1))
        return np.array(routes),np.mean(rep,0)
    def summary(d,r):return [float(d),*np.percentile(r,[2.5,97.5]).tolist()]
    def equal(z):return float(np.mean([z[ix].mean() for ix,_,_,_ in plan]))
    def us(n,s,k):return times[f'{n}_{s}_{k}'][1]
    rec={};pairs={};sqtab={}
    for seed in SEEDS:
        scores={};bs={}
        for n in METHODS:
            tag=f'{n}_{seed}';p=np.load(R/'pred'/(tag+'.npy'));err=p-y
            sqtab[tag]=sq=(err**2).mean(-1)
            rows=[]
            for j,k in enumerate(K):
                rt,t=stats(sq[j])
                scores[n,k]=rt.mean();bs[n,k]=t
                rows.append(dict(k=k,route_mse=rt.tolist(),mse=rt.mean(),rmse=rt.mean()**.5,mae=equal(abs(err[j])),
                    p99=float(np.mean([np.percentile(abs(err[j,ix]),99) for ix,*_ in plan])),us=us(n,seed,k)))
            rec[tag]=dict(rows=rows)
            for ref in ['PC','LM']:
                feasible=[k for k in K if us(n,seed,k)<=us(ref,seed,4)]
                rec[tag][ref]=None if not feasible else [feasible[-1],scores[n,feasible[-1]]]
        for n in METHODS:
            for ref in ['Compact','Transfer','PC']:
                key=f'{ref}_vs_{n}_{seed}'
                term=scores[ref,4];b=scores[n,4]
                pairs[key]=dict(diff=summary(b-term,bs[n,4]-bs[ref,4]),relative=summary(term/b-1,bs[ref,4]/bs[n,4]-1),
                            time_ratio=us(ref,seed,4)/us(n,seed,4))
                if ref=='Compact':print(key,round(b**.5*100,3),np.round(pairs[key]['relative'],4),round(pairs[key]['time_ratio'],3))
    d=R/'scores';d.mkdir()
    np.savez(d/'per_window.npz',**sqtab)
    write(d/'results.json',dict(utc=now(),pred=verify(R/'pred'),blocks=[len(c) for _,_,_,c in plan],rows=rec,pairs=pairs))
    seal(d)
if __name__=='__main__':measure()
