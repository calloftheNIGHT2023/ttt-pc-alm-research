"""Post-primary fixed contrasts. Predictions and scoring run in separate processes."""
from blocks import *
from audit_dct import expit,softmax,totals,average,diffs,sampling
def sign(a):return np.where(a>=0,1,-1).astype('int8')
def fixed(x,z,B):
    M=np.linalg.inv(B.T@B+.2*np.eye(9))
    w0=x['W']
    m=x['m'][:,:,None]
    r=B.T@x['d'][:,:,None]
    w1=M@(r+.2*w0)
    same=(z['fixed'][:,None,:]&(m>0))
    step=M@(r+.2*m*np.tanh(w1/.4))
    diff=-.2*M@(w0*(1-abs(np.tanh(w1/.4))))
    np.testing.assert_allclose((step-w1)[same],diff[same],atol=1.e-12)
    out={'first':((sign(step)!=sign(w0))&same).any(1)}
    for target in ['hard','soft']:
        for hist in ['Full','Reset']:
            name=target+hist
            w=w0;h=0.
            leave=np.zeros_like(z['fixed'])
            for j in range(100):
                q=w-h
                leave|=((sign(q)!=sign(w0))&(m>0)).any(1)
                t=m*(sign(q) if target=='hard' else np.tanh(q/.4))
                if hist=='Full':h=.5*(t-q)
                w=M@(r+.2*t)
            out[name]=sign(w)
            out[name+'_leave']=leave
            if target=='hard':
                np.testing.assert_array_equal(out[name],z[hist])
                if hist=='Full':np.testing.assert_array_equal(leave,z['actual']<=100)
    return out
def locked(x,B,par):
    w0=x['W'];m=x['m'][:,:,None]
    L,V=np.linalg.eigh(B.T@B)
    v=np.array(par['v'])
    d=(x['d']+np.tanh(v[0])*x['grad'])[:,:,None]
    r=B.T@d
    base=(m*m).mean(1,keepdims=True)+.01
    path=[];out={}
    for target in ['soft','hard']:
        for hist in ['Full','Reset']:
            name=target+hist
            w=w0;h=0.
            prev=base
            for j,(b,e,f,t,c) in enumerate(par['table']):
                if name=='softFull':
                    res=((m-abs(w))**2).mean(1,keepdims=True)+.01
                    path.append(.005+np.exp(np.clip(b+e*np.log(res/base)+f*np.log(res/prev),-7,3)))
                    prev=res
                lam=path[j]
                q=w-h if hist=='Full' else w
                tau=.08+np.exp(np.clip(t,-6,3))
                a=m*(sign(q) if target=='hard' else np.tanh(q/tau))
                h=.5*expit(c)*(a-q)
                w=V@((V.T@(r+lam*a))/(L[:,None]+lam))
            energy=((B@w-d)**2).sum(1)+np.exp(np.clip(v[4],-6,5))*((abs(w)-m)**2).sum(1)
            weights=softmax(-np.exp(np.clip(v[3],-5,5))*energy,axis=1)
            chain=expit(np.exp(np.clip(v[1],-5,5))*(m+.05)**np.tanh(v[2])*(w-expit(v[5])*h))
            out[name]=np.clip((weights[:,None]*chain).sum(2),1.e-6,1-1.e-6)
            out[name+'_sd']=chain.std(2)
            out[name+'_sign']=sign(chain-.5)
    return out
def predict():
    d=ROOT/'bridge'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['bridge.py','SOFT_BRIDGE.md','blocks.py','audit_dct.py']},
          parents={k:verify(ROOT/k) for k in ['queries','audit','hard','hard_audit','test_Full']}))
    x=dict(np.load(ROOT/'queries'/'input.npz'))
    z=dict(np.load(ROOT/'hard'/'both.npz'))
    B=geometry()[1]
    params=get(ROOT/'test_Full'/'params.json')
    ref=dict(np.load(ROOT/'test_Full'/'pred.npz'))
    for key in ['fixed']+list(params):
        result={};err=0.
        for i in range(0,len(x['m']),128):
            s=slice(i,i+128)
            data={k:a[s] for k,a in x.items()}
            if key=='fixed':u=fixed(data,{k:a[s] for k,a in z.items()},B)
            else:
                u=locked(data,B,params[key])
                for n,suf in [('softFull',''),('softReset','_path')]:
                    err=max(err,float(np.abs(u[n]-ref[key+suf][s]).max()))
                assert err<1e-7
            for n,a in u.items():result.setdefault(n,[]).append(a)
        print(key,err,flush=True)
        np.savez_compressed(d/(key+'.npz'),**{k:np.concatenate(a) for k,a in result.items()},check=err)
    seal(d)
def score():
    d=ROOT/'bridge'
    parent=verify(d)
    for k,a in get(d/'freeze.json')['parents'].items():assert verify(ROOT/k)==a
    Y=np.load(ROOT/'queries'/'answers.npy')
    m=Y!=0
    h=dict(np.load(ROOT/'hard'/'both.npz'))
    u=dict(np.load(d/'fixed.npz'))
    out={}
    for k in ['low','high']:
        group=h[k]
        mask=group[:,None,:]&m[:,:,None]
        a=dict(chains=int(group.sum()),first=int((u['first']&group).sum()),count=int(mask.sum()))
        for name in ['hardFull','hardReset','softFull','softReset']:
            a[name]=dict(left=int((u[name+'_leave']&group).sum()),miss=int(((u[name]!=np.sign(Y)[:,:,None])&mask).sum()))
        out[k]=a
    ix=sampling()
    den=m.sum(1)[ix].sum(1)
    per={}
    for seed in SEEDS:
        key=f'Full_{seed}'
        u=dict(np.load(d/(key+'.npz')))
        a=dict(check=float(u['check']))
        rows={}
        for t in ['hard','soft']:
            for name in [t+'Full',t+'Reset']:
                rows[name]=totals(u[name],Y)[0]
                per[key+'_'+name]=rows[name]
                a[name]=dict(means=average(rows[name]),sd=float(np.median(u[name+'_sd'][m])),
                 err=float((u[name+'_sign'][m]!=np.sign(Y[m])[:,None]).mean()))
            a[t+'_benefit']=diffs(rows,t+'Full',t+'Reset',ix,den)
        out[key]=a
    dest=ROOT/'bridge_audit'
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/'tasks.npz',**per)
    write(dest/'summary.json',dict(utc=now(),src=parent,results=out))
    seal(dest)
    print('PASS',verify(dest))
if __name__=='__main__':{'predict':predict,'score':score}[sys.argv[1]]()
