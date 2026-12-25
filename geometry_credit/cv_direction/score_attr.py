from score_signed import *
def main():
    a=ROOT/'attribution'
    hashes={'attribution':verify(a),'audit':verify(ROOT/'audit')}
    assert get(a/'freeze.json')['lock']==sha(ROOT/'lock'/'lock.json')
    for k,v in get(a/'freeze.json')['sha'].items():assert sha(HERE/k)==v
    vals=dict(np.load(a/'attr.npz'))
    s=get(ROOT/'audit'/'summary.json')
    rng=np.random.default_rng(1218431)
    ix=np.hstack([rng.integers(i,i+128,(5000,128)) for i in (0,128)])
    rows=[];details={}
    for geo in GEOS:
        pr=ROOT/('test_'+geo)
        assert verify(pr)==s['hashes']['test_'+geo]
        Y=np.load(pr/'answers.npy')>0
        with np.load(pr/'pred.npz') as z:
            K,Q,y=[z[k] for k in ('K','Q','y')]
            G=K.transpose(0,2,1)@K
            for seed in SEEDS:
                key=f'{geo}_Full_{seed}'
                v=z[key+'_phi']
                ell,lo,hi=expit(v[2:5])
                D=np.array([lo,hi])/(1-ell*np.array([lo,hi]))
                b=v[5]*y.mean(1,keepdims=True)
                mu=G.trace(axis1=1,axis2=2)*np.exp(v[0])/64
                f=(z[key]>=0)==Y
                assert np.array_equal(f,(vals[key+'_star']>=0)==Y)
                frac=vals[key+'_above'][:,0]
                diag={k:float(np.median(vals[key+'_'+k])) for k in ['above','angle']}
                diag.update({k:float(vals[key+'_'+k].max()) for k in ['grad','residual']})
                diag.update(weights=D.tolist(),lambda_factors=(np.exp(v[0])/D).tolist(),comparison={})
                details[key]=diag
                for suffix,coef in [('lo',D[0]),('hi',D[1]),('bar',(1-frac)*D[0]+frac*D[1]),('lo100',None),('hi100',None)]:
                    p=vals[key+'_'+suffix]
                    if coef is not None:
                        w=np.linalg.solve(G+np.eye(64)*(mu/coef)[:,None,None],K.transpose(0,2,1)@(y-b)[:,:,None])
                        ref=np.exp(v[6])*((Q@w)[:,:,0]+b)
                        np.testing.assert_allclose(p,ref,atol=2e-10,rtol=1e-9)
                    r=(p>=0)==Y
                    delta=f.mean(1)-r.mean(1)
                    lo1,hi1=np.percentile(delta[ix].mean(1),[2.5,97.5])
                    diag['comparison'][suffix]=dict(acc=float(r.mean()),diff=[float(delta.mean()),float(lo1),float(hi1)],
                                                fixed=int((f&~r).sum()),broken=int((r&~f).sum()))
                    for i,(fa,ra) in enumerate(zip(f.mean(1),r.mean(1))):rows.append([key,suffix,i,fa,ra])
    dest=ROOT/'audit_attr'
    dest.mkdir(exist_ok=False)
    with (dest/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['full','variant','task','full_accuracy','variant_accuracy']);w.writerows(rows)
    write(dest/'summary.json',dict(sources=hashes,details=details))
    write(dest/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(dest)))
    print('PASS',verify(dest))
    for key,h in details.items():
        print(key,h['above'],h['angle'],h['residual'])
        for name,r in h['comparison'].items():print(name,*[round(x*100,4) for x in [r['acc']]+r['diff']],r['fixed'],r['broken'])
if __name__=='__main__':main()
