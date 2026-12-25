"""Independent CPU review. No model or score imports. Reading weights only needs torch."""
from ratings import *
import torch,csv
torch.set_num_threads(1)
def raw():
    with zipfile.ZipFile(Z) as f:
        a=np.zeros((943,1682),int)
        for l in f.open('ml-100k/u.data'):
            i,j,y,_=map(int,l.split())
            assert a[i-1,j-1]==0
            a[i-1,j-1]=y
    return a
def replay(name,seed,x,y,w,scale):
    a='PC' if name in ('Cut','Recalc') else name
    if a in LEARN:
        rec={k:t.numpy().astype(float) for k,t in torch.load(R/'train'/f'{a}_{seed}.pt',map_location='cpu',weights_only=True).items()}
    else:rec={'read':np.zeros((4,3))}
    G=x.T@x;f=x.T@y
    def solve(l,t):
        return np.stack([np.linalg.solve(G+np.eye(D)*r,f+r*b) for r,b in zip(l.ravel(),t)])
    def mix(u,i):
        gain,off,temp=rec['read'][i]
        z=-.5*np.exp(np.clip(temp,-4,4))*((u@x.T-y)**2).sum(1)
        p=np.exp(z-z.max())
        return np.r_[off,np.exp(np.clip(gain,-4,4))*p@u/p.sum()]
    if a in ['Closed','MultiClosed','MLP','Diagonal','ALS','Bias']:
        if a=='Bias':
            u=np.zeros((1,D));u[0,0]=y.sum()/17/scale[0]
        elif a in ['Diagonal','ALS']:
            lam=np.exp(np.clip(rec['loglam'],-8,8)) if a=='Diagonal' else scale**2*np.r_[5.,np.full(42,10.)]
            u=np.linalg.solve(G+np.diag(lam),f)[None]
        else:
            l=np.exp(np.clip(rec['loglam'],-5,4))
            u=solve(np.tile(l,len(w) if a=='MultiClosed' else 1),w if a=='MultiClosed' else np.zeros((1,D)))
            if a=='MLP':
                u+=np.tanh(u@rec['head.0.weight'].T+rec['head.0.bias'])@rec['head.2.weight'].T+rec['head.2.bias']
        return np.stack([mix(u,i) for i in range(4)])
    def seq(w,carry,fixed=None):
        M=-G.copy()
        np.fill_diagonal(M,0.)
        old=w;h=0.;prior=1.;path=[];ans=[]
        msg=M[None]*w[:,:,None]
        for i,(b,e,v,t,c,d) in enumerate(rec['tab']):
            T=np.exp(np.clip(t,-4,3))
            rho=1/(1+np.exp(-c))
            if a=='DenseBP':
                cavity=f[None,:,None]/T+msg.sum(1)[:,:,None]-msg.transpose(0,2,1)
                # log cosh identity
                def logcosh(q):return np.logaddexp(q,-q)
                update=(logcosh(cavity+M/T)-logcosh(cavity-M/T))/2
                msg=rho*msg+(1-rho)*np.clip(update,-np.arctanh(.99999),np.arctanh(.99999))
                u=np.tanh(f/T+msg.sum(1))
            elif a=='MF':
                w=rho*w+(1-rho)*np.tanh((f+w@M)/T)
                u=w
            else:
                err=((1-abs(w))**2).mean(1,keepdims=True)+.05
                l=np.exp(np.clip(b+e*np.log(err)+v*np.log(err/prior),-5,4)) if fixed is None else fixed[i]
                prior=err;path.append(l)
                q=w-h if carry else w+.95*np.tanh(d)*(w-old) if a in ['Dynamic','Hybrid'] else w
                g=rho/2
                s=g*q+(1-g)*np.tanh(q/T)
                h=g/(1-g)*(s-q)
                old,w=w,solve(l,s+h)
                u=w-h if a in ['PC','Local','Hybrid'] else w
            if i+1 in K:ans.append(mix(u,K.index(i+1)))
        return np.stack(ans),path
    p=seq(w,name=='PC',seq(w,True)[1] if name=='Cut' else None)
    return p[0]
def review():
    frozen()
    ds=['input','pre','train','support','out','bench','analysis']
    hashes={k:verify(R/k) for k in ds}
    dt=[get(R/k/'manifest.json')['utc'] for k in ds]
    assert dt==sorted(dt)
    assert get(R/'pre'/'freeze.json')['archive']==sha(Z)
    assert get(R/'bench'/'times.json')['script']==sha(H/'measure.py')
    assert get(R/'analysis'/'status.json')['script']==sha(H/'score.py')
    for d0,k,d1 in [('train','pre','pre'),('train','input','input'),('support','trained','train'),('out','support','support'),('analysis','out','out'),('analysis','timing','bench')]:
        assert get(R/d0/'status.json')[k]==hashes[d1]
    for f in ['verify.py','DIAGNOSIS.md']:hashes[f]=sha(H/f)
    r=raw()
    rep=dict(np.load(R/'input'/'fixed.npz'))
    X=rep['X'];b=rep['b']
    u0,u1,u2=np.split(np.random.default_rng(1219400).permutation(943),[400,640])
    assert all(np.array_equal(i,rep[k]) for k,i in zip(['a','b_train','c'],[u0,u1,u2]))
    for seed in S:
        with np.load(R/'input'/f'{seed}.npz') as train:
            ids=train['usr']
            assert set(ids.ravel())==set(u1)
            si=train['s'];qi=train['q']
            assert not (si[:,:,:,None]==qi[:,:,None,:]).any()
            assert np.array_equal(train['x'],X[si]) and np.array_equal(train['z'],X[qi])
            assert np.array_equal(train['label'],r[ids[:,:,None],qi])
            assert np.array_equal(train['y'],r[ids[:,:,None],si]-b[si])
    sup=dict(np.load(R/'support'/'context.npz'))
    assert 'label' not in sup
    us=sup['usr'];q=sup['q'];s=sup['s'];n=sup['n']
    assert np.array_equal(us,np.repeat(u2,8))
    xs=X[s];ys=r[us[:,None],s]-b[s]
    assert np.array_equal(xs,sup['x']) and np.array_equal(ys,sup['y'])
    start=0;ix=[];rng=np.random.default_rng(1219411)
    for i,j in enumerate(us):
        perm=rng.permutation(np.flatnonzero(r[j]))
        assert np.array_equal(perm[:12],s[i]) and np.array_equal(perm[12:],q[start:start+n[i]])
        ix.append(slice(start,start+n[i]));start+=n[i]
        if i%24==23:assert np.array_equal(sup['w'][i-23:i+1],rng.choice([-1,1],size=(24,8,D)))
    assert start==len(q)
    g=xs.transpose(0,2,1)@xs
    offabs=abs(g[:,np.triu_indices(D,1)[0],np.triu_indices(D,1)[1]])
    _,sigma,vt=np.linalg.svd(xs,full_matrices=False)
    nz=sigma>sigma[:,:1]*1.e-9
    geom=dict(avg_rank=nz.sum(1).mean(),min_rank=int(nz.sum(1).min()),max_rank=int(nz.sum(1).max()),
              offdiag_density=float((offabs>1e-9).mean()),mean_offdiag=offabs.mean())
    del g
    out=get(R/'analysis'/'scores.json')
    labels=r[np.repeat(us,n),q]
    sums=np.load(R/'analysis'/'per_user.npz')
    usermax=0.;coefmax=0.;predmax=0.;cierr=0.
    boot=np.random.default_rng(1219420).choice(303,size=(5000,303))
    audit={};part={}
    for seed in S:
        for name in ARMS:
            k=f'{name}_{seed}'
            with np.load(R/'out'/f'{k}.npz') as f:sc=f['score'].astype(float);co=f['coeff'].astype(float)
            gap=0.
            for i in [0,1207,2423]:
                u=replay(name,seed,xs[i],ys[i],sup['w'][i].astype('d'),rep['scale'])
                gap=max(gap,abs(u-co[:,i]).max())
            audit[k]=gap
            coefmax=max(coefmax,gap)
            row=np.empty((2,4,len(us)))
            for i,sl in enumerate(ix):
                pred=(co[:,i,1:]@X[q[sl]].T+co[:,i,:1]+b[q[sl]]).clip(1,5)
                predmax=max(predmax,abs(pred-sc[:,sl]).max())
                diff=abs(sc[:,sl]-r[us[i],q[sl]])
                row[:,:,i]=[(diff*diff).mean(1),diff.mean(1)]
            usr=row.reshape(2,4,303,8).mean(-1)
            usermax=max(usermax,abs(usr-sums[k]).max())
            if name=='PC':
                pc=usr[0];p=sc;cc=co
            delta=usr[0]-pc
            for j in range(4):
                a=delta[j]
                vals=a[boot].mean(1)
                cierr=max(cierr,abs(np.array([a.mean(),*np.percentile(vals,[2.5,97.5])])-out[k]['diff'][j]).max())
            if name=='Cut':
                assert np.array_equal(p[0],sc[0])
                parts=[];perp=[];align=[];energy=[]
                for i,sl in enumerate(ix):
                    xi=X[q[sl]]
                    dx=cc[2,i,1:]-co[2,i,1:]
                    v=vt[i][nz[i]]
                    rowpart=v.T@(v@dx)
                    assert np.linalg.norm(xs[i]@(dx-rowpart))<1.e-9
                    y0=xi@co[2,i,1:]+b[q[sl]]+co[2,i,0]
                    y1=xi@cc[2,i,1:]+b[q[sl]]+cc[2,i,0]
                    z=y1-y0
                    c=y1.clip(1,5)-y0.clip(1,5)
                    slope=np.divide(c,z,out=np.zeros_like(c),where=z!=0)
                    dr=xi@rowpart*slope;dn=xi@(dx-rowpart)*slope
                    mult=2*labels[sl]-y1.clip(1,5)-y0.clip(1,5)
                    parts.append([(dr*mult).mean(),(dn*mult).mean(),(dr**2).mean(),(dn**2).mean()])
                    d=p[2,sl]-sc[2,sl]
                    align.append((2*d*(labels[sl]-sc[2,sl])).mean());energy.append((d*d).mean())
                    A=np.c_[sc[2,sl],np.ones(len(d))]
                    dp=d-A@np.linalg.lstsq(A,d,rcond=None)[0]
                    perp.append((dp*(2*(labels[sl]-sc[2,sl])-dp)).mean())
                assert abs(np.mean(align)-out[k]['align'])<1e-12 and abs(np.mean(energy)-out[k]['energy'])<1e-12
                assert abs(np.mean(perp)-out[k]['perp_net'][0])<1e-12
                u=np.mean(parts,0)
                assert abs(u[:2].sum()-delta[2].mean())<1.e-6
                part[str(seed)]=dict(row_net=u[0],null_net=u[1],row_energy=u[2],null_energy=u[3],sum_error=abs(u[:2].sum()-delta[2].mean()))
    print(geom,part,usermax,coefmax,predmax,cierr)
    assert usermax<1e-11 and cierr<1e-11 and coefmax<.0003 and predmax<2e-6
    return dict(manifests=hashes,geometry=geom,diagnosis=part,max_user_error=usermax,max_pred_error=predmax,max_boot_error=cierr,
                max_coefficient_error=coefmax,spot_checks=audit,users=len(u2),episodes=len(us),queries=len(q),unique_test_ratings=int((r[u2]>0).sum()))
if __name__=='__main__':
    rec=review()
    d=R/'review'
    if d.exists():
        verify(d);assert get(d/'audit.json')==rec
    else:
        d.mkdir();write(d/'audit.json',rec);seal(d)
    print('verified',verify(d))
