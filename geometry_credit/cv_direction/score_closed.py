from score_signed import *
def evaluate_closed(e):
    rec=get(e/'learned_closed'/'selection.json')
    assert sha(e/'learned_closed'/'selection.json')==get(e/'test_closed'/'open.json')['selection']
    with np.load(e/'learned_closed'/'val.npz') as z:
        for key,n in rec['best'].items():
            names=[f'{key}_{i}' for i in (48,96,144,192)]
            assert n==min(names,key=lambda b:(-z[b][:,0].mean(),z[b][:,1].mean()))
    return rec
def compare(p,q,ix):
    d=p-q
    return [float(d.mean()),*np.percentile(d[ix].mean(1),[2.5,97.5]).tolist()]
def sample():
    rng=np.random.default_rng(1218431)
    return np.hstack([rng.integers(i,i+128,(5000,128)) for i in (0,128)])
def main():
    hashes={k:verify(ROOT/k) for k in ['learned_closed','test_closed','audit']}
    rec=evaluate_closed(ROOT)
    ix=sample()
    details={};rows=[]
    scores=dict(np.load(ROOT/'test_closed'/'pred.npz'))
    for geo in GEOS:
        d=ROOT/('test_'+geo)
        hashes[d.name]=verify(d)
        T=np.load(d/'answers.npy')>0
        with np.load(d/'pred.npz') as z:
            K,Q,y=[z[k] for k in ('K','Q','y')]
            G=K.transpose(0,2,1)@K
            mean=y.mean(1,keepdims=True)
            for seed in SEEDS:
                key=f'{geo}_{seed}'
                name=rec['best'][key]
                v=rec['params'][name]
                mu=G.trace(axis1=1,axis2=2)*np.exp(v[0])/64
                w=np.linalg.solve(G+np.eye(64)*mu[:,None,None],K.transpose(0,2,1)@(y-mean)[:,:,None])
                ref=np.exp(v[2])*((Q@w)[:,:,0]+v[1]*mean)
                np.testing.assert_allclose(ref,scores[key],atol=1e-9,rtol=1e-10)
                p=((ref>=0)==T).mean(1)
                q=((z[f'{geo}_Full_{seed}']>=0)==T).mean(1)
                g=((z['closed']>=0)==T).mean(1)
                r=((z[f'{geo}_Direct_{seed}']>=0)==T).mean(1)
                for i,t in enumerate(zip(p,q,g,r)):rows.append([key,i,*t])
                details[key]=dict(factor=float(np.exp(v[0])),intercept=v[1],acc=float(p.mean()),max_error=float(np.abs(ref-scores[key]).max()),
                    full_vs_fit=compare(q,p,ix),fit_vs_grid=compare(p,g,ix),direct_vs_fit=compare(r,p,ix))
                print(key,details[key])
    d=ROOT/'audit_closed'
    d.mkdir(exist_ok=False)
    with (d/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['model','task','learned','full','grid','direct']);w.writerows(rows)
    write(d/'summary.json',dict(sources=hashes,details=details))
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    print('PASS',verify(d))
if __name__=='__main__':main()
