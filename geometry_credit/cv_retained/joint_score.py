from audit_ret import *
from odds_score import functions
D=Path(os.environ['JOINT_ROOT'])
P=Path(os.environ['ODDS_ROOT'])
def reference(par,arm,X,Q,y,W,mode):
    v,r,c,wt,beta,table=[np.array(par[key]) for key in ['v','read','ctrl','wgt','beta','table']]
    b=v[5]*y.mean()
    t=y[:,None]
    G=X.T@X;I=np.eye(64)
    sc=G.trace()/64
    mu,p=np.exp(v[:2])*sc
    ell,lo,hi=expit(v[2:5])
    if arm in ['Plain','Closed','Weighted']:
        a=np.ones_like(t)
        if arm=='Weighted':
            logits=wt[0]*t*(X@W.mean(1,keepdims=True)+b)+wt[1]*((X**2).sum(1,keepdims=True)/(G.trace()/128)-1)+wt[2]*(cos(X,X)@t)*t/8
            a=np.exp(np.clip(logits,-4,4));a/=a.mean()
        sol=np.linalg.solve(X.T@(X*a)+mu*I,X.T@(a*(t-b)))
        if arm=='Plain':return np.exp(v[6])*(Q@sol+b)[:,0]
        if arm=='Closed':return functions(None,(X,Q,y),beta,(Q@sol+b)[:,0],(t-X@sol-b)[:,0])
    h=0.;prev=1.;snaps=[]
    L,V=np.linalg.eigh(G)
    for j,row in enumerate(table):
        z=X@W+b
        adj=z if arm=='Reset' else z-h
        corr=np.where(t*adj<1,lo,hi)*(t-adj)
        h=ell*corr
        if j+1 in [2,4,8,16]:snaps.append(h*((1-ell*lo)/(ell*lo)))
        if arm=='Weighted':
            W=np.repeat(sol,32,1)
            if j==15:break
            continue
        rss=((t-z)**2).mean(0)+1e-6
        base,d,f=row
        a=base+d*np.log(rss)+f*np.log(rss/prev)
        prev=rss
        eta=1.
        if arm in ['Observer','Direct']:
            a+=c[0]*np.maximum(1-t*z,0).mean(0)
            eta=expit(c[1]+c[2]*j/99)
        gamma=sc*np.exp(np.clip(a,-16,5))
        target=t if arm in ['Observer','Direct'] or mode=='off' else adj+corr+h
        rhs=X.T@(target-b)+(p+eta*gamma)*W
        W=V@((V.T@rhs)/(L[:,None]+mu+p+gamma))
    res=t-b-X@W
    weights=softmax(-np.exp(v[7])*(res**2).mean(0))
    u=res@weights if arm in ['Direct','Last'] else sum(a*(s@weights) for a,s in zip(softmax(r[4:]),snaps))
    if mode=='remove':beta[3]=0.
    return functions(None,(X,Q,y),beta,Q@W@weights+b,u)
def main():
    sel=get(D/'lock'/'selection.json')
    assert verify(P/'queries')==sel['query']
    for n,h in sel['sha'].items():assert sha(HERE/n)==h
    hashes={'lock':verify(D/'lock')}
    z=dict(np.load(P/'queries'/'input.npz'))
    train={};preds={};errors={};dig={};times={}
    for a,h in sel['sources'].items():
        d=D/a;te=D/('test_'+a)
        hashes[a]=verify(d);hashes[te.name]=verify(te)
        assert h==hashes[a]
        assert get(te/'open.json')['lock']==sha(D/'lock'/'selection.json')
        hist=[json.loads(r) for r in (d/'steps.jsonl').read_bytes().splitlines()]
        assert len(hist)==192
        for r in hist:
            ix=r['seed'],r['j']
            assert dig.setdefault(ix,r['dig'])==r['dig']
        data=get(d/'models.json')
        with np.load(te/'pred.npz') as zz:
            for k in zz.files:
                mode=k.split('_')[2] if len(k.split('_'))==3 else 'orig'
                par=data[k.split('_')[1]]
                preds[k]=zz[k]
                errors[k]=max(float(abs(reference(par,a,z['K'][i],z['Q'][i],z['y'][i],z['W'][i],mode)-preds[k][i]).max()) for i in (0,128))
        train[a]=dict(n=len(hist),maxgrad=max(math.hypot(*r['norm'].values()) for r in hist),seconds=sum(r['seconds'] for r in hist))
        times[a]=sum(sum(x) for x in get(te/'times.json').values())/512*1000
    assert len(dig)==192 and max(errors.values())<1e-8,errors
    for row in (P/'Full'/'train.jsonl').read_bytes().splitlines():
        r=json.loads(row)
        assert r['dig']==dig[r['seed'],r['j']]
    Y=np.load(P/'queries'/'answers.npy')
    rng=np.random.default_rng(1218631)
    ix=np.hstack([rng.integers(i,i+128,(5000,128)) for i in (0,128)])
    means={};details={};rows=[]
    for k,p in preds.items():
        a=((p>=0)==(Y>0)).mean(1)
        l=np.logaddexp(0,-Y*p).mean(1)
        means[k]=[float(a.mean()),float(l.mean())]
        rows.extend([[k,i,ai,li] for i,(ai,li) in enumerate(zip(a,l))])
    for seed in SEEDS:
        k=f'Full_{seed}'
        details[k]={n:summarize(preds[k],p,Y,ix) for n,p in preds.items() if n!=k and str(seed) in n}
    d=D/'audit'
    d.mkdir(exist_ok=False)
    with (d/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['model','task','accuracy','loss']);w.writerows(rows)
    write(d/'summary.json',dict(sha=hashes,train=train,ms=times,errors=errors,means=means,comparisons=details))
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    print('PASS',verify(d))
if __name__=='__main__':main()
