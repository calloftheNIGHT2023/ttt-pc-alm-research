from audit_vision import *
def run():
    rng=np.random.default_rng(1218331)
    ix=np.hstack([rng.integers(k,k+128,(5000,128)) for k in (0,128)])
    def ci(x):return [float(x.mean()),*np.percentile(x[ix].mean(1),[2.5,97.5]).tolist()]
    records={};tail={};per={}
    with (ROOT/'audit'/'tasks.csv').open() as f:rows=list(csv.DictReader(f))
    for geo in GEOS:
        d=ROOT/('cross_'+geo)
        verify(d)
        for k,v in get(d/'freeze.json')['sha'].items():assert sha(HERE/k)==v
        Y=np.load(ROOT/('pred_'+geo)/'binary_answers.npy')
        with np.load(d/'pred.npz') as p,np.load(ROOT/'semantic'/('pred_'+geo)/'outputs.npz') as f:
            for seed in SEEDS:
                for a in ARMS:
                    key=f'{geo}_{a}_{seed}'
                    main={'Full':'11','Reset':'01','Ridge':'00'}[a]
                    np.testing.assert_allclose(f[key+'pred'],p[key+main],atol=1.e-9,rtol=1.e-9)
                    acc={t:((p[key+t]>=.5)==Y).mean(1) for t in ['00','01','10','11']}
                    per.update({key+k:v for k,v in acc.items()})
                    records[key]=dict(history_zero=ci(acc['10']-acc['00']),history_anchor=ci(acc['11']-acc['01']),
                      center_nohist=ci(acc['01']-acc['00']),center_hist=ci(acc['11']-acc['10']))
                    z=np.array([float(t['value']) for t in rows if t['model']==key and t['metric']=='amp'])
                    tail[key]=dict(median=float(np.median(z)),p95=float(np.quantile(z,.95)),peak=float(z.max()),
                         over001=int((z>.01).sum()),share=float(z.max()/z.sum()))
    dest=ROOT/'cross_audit'
    dest.mkdir(exist_ok=False)
    write(dest/'summary.json',dict(effects=records,tail=tail))
    np.savez(dest/'tasks.npz',**per)
    print(seal(dest))
if __name__=='__main__':run()
