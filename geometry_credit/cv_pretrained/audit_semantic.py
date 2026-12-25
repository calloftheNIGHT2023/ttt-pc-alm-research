"""Score sealed natural-label predictions independently."""
from audit_vision import *
SUB=ROOT/'semantic'
def assess(C):
    rng=np.random.default_rng(1218331)
    ix=np.hstack([rng.integers(k,k+128,(5000,128)) for k in [0,128]])
    def ci(v):return [float(v.mean()),*np.percentile(v[ix].mean(1),[2.5,97.5]).tolist()]
    R={}
    for s in SEEDS:
        for geo in GEOS:
            f=C[f'{geo}_Full_{s}']
            R[f'{geo}_{s}']={k:ci(f-C[f'{geo}_{k}_{s}']) for k in ['Reset','Ridge']}
            R[f'{geo}_{s}']['linear']=ci(f-C[geo+'_linear'])
        R[f'white-raw_{s}']={arm:ci(C[f'white_{arm}_{s}']-C[f'raw_{arm}_{s}']) for arm in ARMS}
    return R
def main():
    verify(SUB/'validation')
    info=get(SUB/'validation'/'lock.json')
    for fn,v in info['sha'].items():assert sha(HERE/fn)==v
    for k,h in info['sources'].items():assert verify(SUB/k)==h
    assert info['utc']<get(ROOT/'test_features'/'freeze.json')['utc']
    steps={};gstats={};means={};out={};checks={};mse={};timing={};bounds={}
    for geo in GEOS:
        p=ROOT/('pred_'+geo)
        d=SUB/('pred_'+geo)
        verify(d)
        assert verify(p)==get(d/'freeze.json')['base']
        assert get(d/'freeze.json')['lock']==sha(SUB/'validation'/'lock.json')
        timing.update(get(d/'timing.json'))
        with np.load(p/'binary.npz') as f:
            z={k:f[k] for k in ['K','Q','W','y','linear']}
        z.update(dict(np.load(d/'outputs.npz')))
        Y=np.load(p/'binary_answers.npy')
        def acc(pred):return ((pred>=.5)==Y).mean(1)
        out[geo+'_linear']=acc(z['linear'])
        per=[]
        for X,y in zip(z['K'],z['y']):
            neg=X[y==0];pos=X[y==1]
            s=np.linalg.svd(neg,compute_uv=False)[-1] if len(neg)>=64 else 0.
            t=np.linalg.svd(pos,compute_uv=False)[0]
            per.append([int(s>1e-10),len(pos)*s*s/(t*t+s*s)/len(y)])
        bounds[geo]=dict(fullrank=sum(i[0] for i in per),mean_lower=float(np.mean([i[1] for i in per])))
        for arm in ARMS:
            name=f'{geo}_{arm}'
            train=log(SUB/name/'steps.jsonl')
            for row in train:
                tag=(row['seed'],row['step'])
                assert steps.setdefault(tag,row['input_hash'])==row['input_hash']
            failures=get(SUB/name/'failures.json')
            with np.load(SUB/('dev_'+name)/'tasks.npz') as valid:
                for seed in SEEDS:
                    key=name+'_'+str(seed)
                    picked=info['models'][key]
                    assert min(picked['all'],key=lambda n:valid[n].mean())==picked['fn']
                    assert picked['sha']==sha(SUB/name/picked['fn'])
                    example=[v for v in train if v['seed']==seed]
                    gstats[key]=dict(all=training_stats(example),failures=[v for v in failures if v['seed']==seed])
                    for init in ['flat','pulse']:
                        a=[v for v in example if v['init']==init]
                        assert len(a)==192 or gstats[key]['failures']
                        if a:gstats[key][init]=training_stats(a)
                    r=z[key+'rss']
                    wt=softmax(-np.exp(z[key+'phi'][-1])*r/r.min(1,keepdims=True).clip(min=1e-12),axis=1)
                    P=(wt[:,None]*z[key+'chains']).sum(2)
                    np.testing.assert_allclose(wt,z[key+'wt'],atol=1e-10,rtol=1e-10)
                    np.testing.assert_allclose(P,z[key+'pred'],atol=1e-10,rtol=1e-10)
                    out[key]=acc(P)
                    mse[key]=float(np.mean(((P-Y)**2).mean(1)/Y.var(1,ddof=1).clip(min=1e-8)))
                    checks[key]=[direct(z,key,i) for i in [0,128]]
    means={k:float(v.mean()) for k,v in out.items()}
    diffs=assess(out)
    dest=SUB/'audit'
    dest.mkdir(exist_ok=False)
    write(dest/'summary.json',dict(accuracy=means,nmse=mse,differences=diffs,training=gstats,ms=timing,
          bounds=bounds,check=checks,streams=len(steps)))
    with (dest/'tasks.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','task','accuracy'])
        for k,v in out.items():w.writerows((k,j,a) for j,a in enumerate(v))
    print(seal(dest),means,diffs)
if __name__=='__main__':main()
