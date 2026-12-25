"""Independent numpy inference, scoring and integer arithmetic coding."""
from blocks import *
from scipy.special import expit,softmax
import csv
def counts(x):
    return np.clip(np.rint(x*65536),1,65535).astype(int).tolist()
def pack(probs,truth):
    P=counts(probs)
    top=1<<32;half=top//2;q=half//2
    l=0;u=top-1;pending=0;out=[]
    def emit(bit):
        nonlocal pending
        out.append(bit)
        out.extend([1-bit]*pending)
        pending=0
    for p,t in zip(P,truth.tolist()):
        cut=l+((u-l+1)*(65536-p)//65536)
        if t:l=cut
        else:u=cut-1
        while True:
            if u<half:emit(0)
            elif l>=half:emit(1);l-=half;u-=half
            elif l>=q and u<3*q:pending+=1;l-=q;u-=q
            else:break
            l*=2;u=u*2+1
    pending+=1;emit(int(l>=q))
    return np.packbits(out).tobytes(),len(out)
def unpack(probs,encoded):
    stream=iter(np.unpackbits(np.frombuffer(encoded,dtype=np.uint8)).tolist())
    l=0;u=(1<<32)-1;half=1<<31;q=1<<30
    code=0
    for _ in range(32):code=2*code+next(stream,0)
    result=[]
    for p in counts(probs):
        cut=l+((u-l+1)*(65536-p)//65536)
        t=code>=cut
        result.append(t)
        if t:l=cut
        else:u=cut-1
        while True:
            if u<half:offset=0
            elif l>=half:offset=half
            elif l>=q and u<3*q:offset=q
            else:break
            l=(l-offset)*2;u=(u-offset)*2+1;code=(code-offset)*2+next(stream,0)
    return np.array(result)
def replay(x,i,arm,P,top=False,flat=False,path=None,perm=False):
    from scipy.fft import idct
    U=idct(np.eye(8),norm='ortho',axis=0)
    F=np.stack([np.outer(U[:,a],U[:,s-a]) for s in range(1,4) for a in range(s+1)])
    B=np.c_[F[:,0,:],F[:,:,0]].T
    if top:B=B[:8]
    G=B.T@B
    v=np.array(P['v'])
    d=x['d'][i,:len(B)]+(0. if flat else np.tanh(v[0]))*x['grad'][i,:len(B)]
    r=B.T@d
    m=x['m'][i,:,None]
    w=x['W'][i].copy()
    gain=np.exp(np.clip(v[1],-5,5));fac=(m+.05)**np.tanh(v[2])
    I=np.eye(9)
    if arm=='Enum':
        from itertools import product
        z=np.array(list(product([-1.,1.],repeat=9))).T
        e=((B@(z*m)-d[:,None])**2).sum(0)
        return np.clip((z>0)@softmax(-gain*e),1e-6,1-1e-6),None
    if arm=='Closed':
        sol=np.linalg.solve(G+(.005+np.exp(v[6]))*I,r)
        return np.clip(expit(gain*fac[:,0]*sol),1e-6,1-1e-6),None
    h=0.;cur=0.;p0=w
    history=[]
    if arm=='MultiClosed':
        l=.005+np.exp(v[6])
        w=np.linalg.solve(G+l*I,r[:,None]+l*w)
    else:
        base=float(np.mean(m*m))+.01
        prev=base
        for j,(b,e,f,t,c) in enumerate(P['table']):
            res=((m-abs(w))**2).mean(0)+.01
            l=.005+np.exp(np.clip(b+e*np.log(res/base)+f*np.log(res/prev),-7,3)) if path is None else path[j]
            history.append(l);prev=res
            tau=.08+np.exp(np.clip(t,-6,3))
            if arm=='MeanField':
                a=expit(c-l)
                off=G-np.diag(np.diag(G))
                w=(1-a)*w+a*m*np.tanh(m*(r[:,None]-off@w)/tau)
                continue
            q=w-h if arm=='Full' else w+.95*np.tanh(c)*(w-p0) if arm=='Dynamic' else w
            target=m*np.tanh(q/tau)
            if arm in ['Full','Reset']:
                h=.5*expit(c)*(target-q)
                if perm:h=np.roll(h,1,axis=0)
            p0=w
            w=np.linalg.solve(G+I*l[:,None,None],(r[:,None]+l*target).T[:,:,None])[:,:,0].T
        if arm in ['Full','Reset']:cur=expit(v[5])*h
    e=((B@w-d[:,None])**2).sum(0)+np.exp(np.clip(v[4],-6,5))*((abs(w)-m)**2).sum(0)
    prob=expit(gain*fac*(w-cur))@softmax(-np.exp(np.clip(v[3],-5,5))*e)
    return np.clip(prob,1e-6,1-1e-6),history
def sampling():
    g=np.random.default_rng(1218731)
    return np.hstack([g.integers(t,t+1024,size=(5000,1024),dtype=np.int32) for t in (0,1024)])
def totals(p,T):
    ok=T!=0
    loss=-np.log2(np.where(T>0,p,1-p))
    err=((p>=.5)!=(T>0))&ok
    return np.stack([ok.sum(1),(loss*ok).sum(1),err.sum(1),(4*T*T*err).sum(1)],1),err
def average(x):
    a,b,c,d=x.sum(0)
    return [float(b/a),float(c/a),float(d/len(x))]
def diffs(rows,a,b,ix,den):
    d=rows[b]-rows[a]
    def stat(t,k):
        vals=np.concatenate([t[i].sum(1) for i in np.array_split(ix,20)])/k
        return [float(t.sum()/(len(t) if np.isscalar(k) else rows[a][:,0].sum())),*np.percentile(vals,[2.5,97.5]).tolist()]
    return [stat(d[:,1],den),stat(d[:,2],den),stat(d[:,3],len(d))]
def compare(rows,ix,just_bits=False):
    ret={}
    den=rows[next(iter(rows))][:,0][ix].sum(1)
    for seed in SEEDS:
        a=f'Full_{seed}';r=f'Reset_{seed}'
        others=[f'{m}_{seed}' for m in ARMS if m!='Full']+[a+s for s in ['_swap','_path','_shuffle','_flat','_top']]
        pairs=[(a,b) for b in others]+[(r+s,r) for s in ['_swap','_path']]+[(a+'_top',b+'_top') for b in [r,f'Dynamic_{seed}',f'Closed_{seed}']]
        for f,g in pairs:
            k=f+' vs '+g
            if just_bits:
                t=rows[g][:,1]-rows[f][:,1]
                vals=np.concatenate([t[i].sum(1) for i in np.array_split(ix,20)])/den
                ret[k]=[float(t.sum()/rows[f][:,0].sum()),*np.percentile(vals,[2.5,97.5]).tolist()]
            else:ret[k]=diffs(rows,f,g,ix,den)
    return ret
def main():
    hashes={k:verify(ROOT/k) for k in ['data','lock','preflight','queries']}
    sel=get(ROOT/'lock'/'selection.json')
    for n,h in sel['sha'].items():assert sha(HERE/n)==h
    q=get(ROOT/'queries'/'freeze.json')
    assert q['lock']==sha(ROOT/'lock'/'selection.json') and q['utc']>sel['utc']
    x=dict(np.load(ROOT/'queries'/'input.npz'))
    assert len(np.unique(x['ids']))==2048
    assert np.array_equal(abs(x['W']),np.broadcast_to(x['m'][:,:,None],x['W'].shape))
    with np.load(ROOT/'data'/'1218711.npz') as z:val=z['Y']
    preds={};errs={};stats={};train={};times={};pair={}
    for arm in ARMS:
        tr=ROOT/arm;va=ROOT/('valid_'+arm);te=ROOT/('test_'+arm)
        for a in [tr,va,te]:hashes[a.name]=verify(a)
        for a in [tr,va]:assert hashes[a.name]==sel['parents'][a.name]
        assert get(te/'freeze.json')['input']==hashes['queries']
        hist=[json.loads(l) for l in (tr/'steps.jsonl').read_bytes().splitlines()]
        assert len(hist)==len(inits(arm))*2*96
        for h in hist:
            assert abs(math.hypot(*h['g'])-h['norm'])<1.e-10
            j=h['seed'],h['j'];assert pair.setdefault(j,h['hash'])==h['hash']
        P=get(te/'params.json')
        train[arm]=dict(steps=len(hist),gradmax=max(h['norm'] for h in hist),over=sum(h['norm']>1 for h in hist),seconds=sum(h['time'] for h in hist))
        with np.load(va/'pred.npz') as z,np.load(te/'pred.npz') as p:
            for seed in SEEDS:
                k=f'{arm}_{seed}'
                rec=sel['models'][k]
                assert rec['sha']==sha(tr/rec['name'])
                scores={t:average(totals(z[t],val)[0])[0] for t in rec['scores']}
                for a,v in scores.items():assert abs(v-rec['scores'][a])<1.e-10
                assert min(scores,key=scores.get)==rec['name']
                times[k]=sum(get(te/'timing.json')[k])*1000/2048
                if arm=='Full':
                    stats[k]=dict(ess=float(np.mean(p[k+'_ess'])),sd=float(np.median(p[k+'_sd'][x['m']>0])))
                for i in [0,1024]:
                    raw,path=replay(x,i,arm,P[k])
                    checks={'':raw,'_top':replay(x,i,arm,P[k],top=True)[0],'_flat':replay(x,i,arm,P[k],flat=True)[0]}
                    if arm in ['Full','Reset']:
                        o='Reset' if arm=='Full' else 'Full'
                        checks['_swap']=replay(x,i,o,P[k])[0]
                        checks['_path']=replay(x,i,o,P[k],path=path)[0]
                        if arm=='Full':checks['_shuffle']=replay(x,i,arm,P[k],path=path,perm=True)[0]
                    for suffix,u in checks.items():
                        n=k+suffix
                        errs[n]=max(errs.get(n,0.),float(np.abs(p[n][i]-u).max()))
            for n in p.files:
                if not n.endswith(('_ess','_sd')):preds[n]=p[n]
        print('replay',arm,max(errs.values()),flush=True)
    assert max(errs.values())<1e-7
    T=np.load(ROOT/'queries'/'answers.npy')
    np.testing.assert_allclose(x['m']*x['scale'],abs(T),atol=1e-10)
    rows={};wrong={};means={};codes={};streams={}
    for k,p in preds.items():
        assert p.shape==T.shape and np.isfinite(p).all()
        rows[k],wrong[k]=totals(p,T)
        means[k]=average(rows[k])
        if k.count('_')==1:
            prob=p[T!=0];truth=T[T!=0]>0
            buf,num=pack(prob,truth)
            assert np.array_equal(unpack(prob,buf),truth)
            codes[k]=[num,len(buf),num/len(prob)]
            streams[k]=buf
    print('coding checked',flush=True)
    d=ROOT/'audit'
    comp=compare(rows,sampling())
    flips={}
    for n in comp:
        a,b=n.split(' vs ')
        flips[n]=[int((wrong[b]&~wrong[a]).sum()),int((wrong[a]&~wrong[b]).sum())]
    d.mkdir(exist_ok=False)
    for n,u in streams.items():
        with (d/(n+'.bin')).open('xb') as f:f.write(u)
    with (d/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['method','task','count','bits','err','mse'])
        for k,v in rows.items():w.writerows([[k,i,*row] for i,row in enumerate(v)])
    write(d/'summary.json',dict(hashes=hashes,train=train,paired=len(pair),maxcheck=max(errs.values()),errors=errs,ms=times,
        count=int((T!=0).sum()),empty=int((T==0).all(1).sum()),means=means,coding=codes,details=stats,comparisons=comp,flips=flips))
    seal(d)
    print('PASS',verify(d))
if __name__=='__main__':main()
