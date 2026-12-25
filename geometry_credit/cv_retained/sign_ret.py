from audit_ret import *
def diagnostic(K,y,a,tau):
    C=softmax(tau*cos(K,K),axis=1)
    r=C@a
    low=[];high=[]
    for t in [-1,1]:
        low.append(np.max(r[(y==t)&(a>1e-9)],initial=-np.inf))
        high.append(np.min(r[(y==t)&(a< -1e-9)],initial=np.inf))
    own=any(l>h+1e-9 for l,h in zip(low,high))
    cross=low[0]>high[1]+1.e-9
    aligned=bool(np.min(y*a)>1.e-9)
    err=None
    if aligned:
        g=2.*max(1.,float(np.abs(r).max()))
        u=a/g
        D=u/(y-C@u)
        assert D.min()>0
        ref=np.linalg.solve(C+np.diag(1/D),y)
        err=float(abs(ref*g-a).max())
        assert err<1.e-9
    return [own,cross,aligned,err,float((a*y).min()),int((a*y<0).sum())]
def run():
    rec=get(ROOT/'audit'/'summary.json')
    d=ROOT/'sign'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha={k:sha(HERE/k) for k in ['sign_ret.py','SIGN_TEST.md']},src=verify(ROOT/'audit')))
    for k in ['queries','test_Full']:assert verify(ROOT/k)==rec['sha'][k]
    x=dict(np.load(ROOT/'queries'/'input.npz'))
    z=dict(np.load(ROOT/'test_Full'/'pred.npz'))
    summary={}
    for seed in SEEDS:
        k=f'Full_{seed}'
        a=(z[k+'_credit']+z[k+'_basic'])[:,:,0]
        rows=[diagnostic(K,y,v,t) for K,y,v,t in zip(x['K'],x['y'],a,z[k+'_tau'])]
        summary[k]=dict(same=sum(int(r[0]) for r in rows),cross=sum(int(r[1]) for r in rows),possible=sum(int(not(r[0] or r[1])) for r in rows),
                     constructed=sum(int(r[2]) for r in rows),max_error=max([r[3] for r in rows if r[2]],default=None),
                     negative=sum(r[5] for r in rows),min_alignment=min(r[4] for r in rows))
        with (d/(k+'.csv')).open('x',newline='') as f:
            w=csv.writer(f);w.writerow(['same','cross','aligned','error','min','negative']);w.writerows(rows)
    write(d/'summary.json',summary)
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    print(summary)
if __name__=='__main__':run()
