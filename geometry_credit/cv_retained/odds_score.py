from audit_ret import *
OUT=Path(os.environ['ODDS_ROOT'])
def functions(k,z,v,lin,u):
    x,q,t=z
    temp=np.exp(np.clip(v[2],np.log(.1),np.log(64)))
    E=np.exp(temp*cos(q,x))
    alpha=np.exp(np.clip(v[3],-4,4)*t*u)
    pos=(E@((t>0)*alpha)[:,None])[:,0]
    neg=(E@((t<0)*alpha)[:,None])[:,0]
    return np.exp(v[0])*lin+np.exp(v[1])*np.log((pos+1e-8)/(neg+1e-8))+v[4]*t.mean()
def cert(Z,X,y,u,v,both):
    s=np.exp(np.clip(v[2],np.log(.1),np.log(64)))*cos(Z,X)
    E=np.exp(s)
    A=softmax(s,axis=-1)
    B=np.column_stack([np.ones(len(Z)),Z,A]+([E/np.exp(s.max())] if both else []))
    def L(w):
        return np.exp(v[1])*(np.log(E@((y>0)*w)+1e-8)-np.log(E@((y<0)*w)+1e-8))
    total=L(np.exp(np.clip(v[3],-4,4)*y*u))
    target=np.stack([total,total-L(np.ones_like(y))],1)
    sol,_,rank,_=np.linalg.lstsq(B,target,rcond=1e-11)
    err=target-B@sol
    return [rank,*np.sqrt((err**2).mean(0)),*np.sqrt((err[128:192]**2).mean(0))]
def run():
    sel=get(OUT/'lock'/'selection.json')
    assert sel['utc']<get(OUT/'queries'/'open.json')['utc']
    hashes={k:verify(OUT/k) for k in ['lock','queries']}
    for n,h in sel['sha'].items():assert sha(HERE/n)==h
    z=dict(np.load(OUT/'queries'/'input.npz'))
    assert all(len(set(ids))==192 for ids in z['ids'])
    refs={};pair={};err={};probes=[];stats={}
    for arm,h in sel['sources'].items():
        tr=OUT/arm;te=OUT/('test_'+arm)
        assert h==verify(tr)
        hashes[arm]=h;hashes[te.name]=verify(te)
        assert get(te/'input.json')['queries']==hashes['queries']
        if arm!='Kernel':
            for x in (tr/'train.jsonl').read_bytes().splitlines():
                row=json.loads(x);j=row['seed'],row['j']
                assert pair.setdefault(j,row['dig'])==row['dig']
        with np.load(te/'pred.npz') as p:
            refs.update({k:p[k] for k in p.files if not k.startswith('saved_')})
            if arm=='Kernel':continue
            for seed in SEEDS:
                k=f'{arm}_{seed}'
                for variant in ['zero','res','cred']:
                    n=k+'_'+variant
                    if n not in sel['models']:continue
                    v=sel['models'][n]
                    u=p['saved_'+k+'_'+variant] if variant!='zero' else np.zeros_like(z['y'])
                    lin=p['saved_'+k+'_lin']
                    pred=p[n]
                    diffs=[];c=[]
                    for i,(X,Q,y) in enumerate(zip(z['K'],z['Q'],z['y'])):
                        ref=functions(k,(X,Q,y),v,lin[i],u[i])
                        diffs.append(float(np.abs(ref-pred[i]).max()))
                        if variant=='cred' and arm=='Full':
                            b=np.array(v);b[3]=0.
                            rb=functions(k,(X,Q,y),b,lin[i],u[i])
                            np.testing.assert_allclose(rb,p[k+'_nobeta'][i],atol=1e-10,rtol=1e-10)
                            Z=np.vstack([X,Q])
                            U=X/np.linalg.norm(X,axis=1,keepdims=True)
                            H=np.vstack([Z,X*2,X*.5,U+np.roll(U,1,axis=0),U+np.roll(U,7,axis=0)])
                            norm=np.linalg.norm(H[-256:],axis=1,keepdims=True)
                            H[-256:]/=norm
                            a=cert(Z,X,y,u[i],v,False)
                            b=cert(H,X,y,u[i],v,True)
                            probes.append([k,i,*a,*b]);c.append(a+b)
                    err[n]=max(diffs)
                    assert err[n]<1.e-8
                    if c:
                        a=np.array(c)
                        stats[k]=dict(median=np.median(a,axis=0).tolist(),n=(a[:,[1,2,6,7]]>1e-7).sum(0).tolist())
        print(arm,flush=True)
    assert len(pair)==192
    Y=np.load(OUT/'queries'/'answers.npy')
    assert Y.shape==(256,64)
    rng=np.random.default_rng(1218631)
    ix=np.hstack([rng.integers(i,i+128,(5000,128)) for i in (0,128)])
    means={};details={};rows=[]
    for k,p in refs.items():
        a=((p>=0)==(Y>0)).mean(1)
        l=np.logaddexp(0,-Y*p).mean(1)
        means[k]=[float(a.mean()),float(l.mean())]
        rows.extend([[k,i,ai,li] for i,(ai,li) in enumerate(zip(a,l))])
    for seed in SEEDS:
        k=f'Full_{seed}_cred'
        details[k]={n:summarize(refs[k],p,Y,ix) for n,p in refs.items() if n!=k and str(seed) in n}
    d=OUT/'audit'
    d.mkdir(exist_ok=False)
    col=['rank','rms','increment','q_rms','q_incr']
    for name,header,values in [('tasks',['model','task','accuracy','loss'],rows),('certificate',['model','task']+col+['extended_'+n for n in col],probes)]:
        with (d/(name+'.csv')).open('x',newline='') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(values)
    write(d/'summary.json',dict(sha=hashes,images=len(np.unique(z['ids'])),unique_train=len(pair),errors=err,cert=stats,means=means,comparisons=details))
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    print('PASS',verify(d))
if __name__=='__main__':run()
