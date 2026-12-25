"""Local evidence bundle. Recheck rates, raw grad norms, scores, paired intervals without torch."""
from score import *
import shutil
dest=HERE/'evidence'
def collect(src):
    dest.mkdir(exist_ok=False)
    for stage in ['diagnostic','screen','train','anchor1218101','anchor1218102','validation','prediction','audit','replay','sensitivity']:
        verify(src/stage)
        d=dest/stage
        d.mkdir()
        for file in (src/stage).iterdir():
            if file.suffix in {'.json','.jsonl','.csv'} or file.name=='validation.npz':
                shutil.copyfile(file,d/file.name)
    shutil.copyfile(BASE/'training'/'steps.jsonl',dest/'original.jsonl')
    write(dest/'index.json',{p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()})
def check():
    assert verify(dest/'sensitivity')==sha(dest/'sensitivity'/'manifest.json')
    assert sha(HERE/'precision.py')==get(dest/'sensitivity'/'freeze.json')['code']
    assert sha(dest/'prediction'/'manifest.json')==get(dest/'sensitivity'/'freeze.json')['source']
    for f,v in get(dest/'index.json').items():assert sha(dest/f)==v
    for path in dest.iterdir():
        if path.is_dir():
            h=get(path/'manifest.json')['sha']
            for k,v in files(path).items():assert h[k]==v
    for folder in ['diagnostic','screen','anchor1218101','anchor1218102','replay']:
        for f,h in get(dest/folder/'freeze.json')['sha'].items():assert sha(HERE/f)==h
    for f,h in get(dest/'train'/'freeze.json')['config']['sha'].items():assert sha(HERE/f)==h
    lock=get(dest/'validation'/'lock.json')
    for f,h in lock['sha'].items():assert sha(HERE/f)==h
    assert get(dest/'prediction'/'open.json')['lock']==sha(dest/'validation'/'lock.json')
    assert get(dest/'replay'/'freeze.json')['lock']==sha(dest/'validation'/'lock.json')
    with np.load(dest/'validation'/'validation.npz') as z:
        for k,c in lock['models'].items():
            assert c['file']==min(c['means'],key=lambda a:z[a].mean())
    s=get(dest/'audit'/'summary.json')
    with (dest/'audit'/'tasks.csv').open() as f:rows=list(csv.DictReader(f))
    E={}
    for key,t in s['test'].items():
        subset=[r for r in rows if r['model']==key]
        assert [int(r['task']) for r in subset]==list(range(256))
        E[key]=np.array([float(r['nmse']) for r in subset])
        np.testing.assert_allclose(E[key].mean(),t['nmse'],rtol=1e-11)
    rng=np.random.default_rng(1218231)
    ix=np.hstack((rng.integers(0,128,(5000,128)),rng.integers(128,256,(5000,128))))
    for key,comparisons in s['comparisons'].items():
        for kind,expected in comparisons.items():
            x=E[key]-E[key[:7]+'_native_Full'] if kind=='new_minus_old' else E[key[:7]+'_'+kind+'_Reset']-E[key]
            np.testing.assert_allclose([x.mean(),*np.percentile(x[ix].mean(1),[2.5,97.5])],expected,rtol=1e-11,atol=1e-12)
    train=log(dest/'original.jsonl')
    for u in train:u.update(arm='native',method=u['mode'])
    for f in ['train','anchor1218101','anchor1218102']:train.extend(log(dest/f/'train.jsonl'))
    for key,info in s['train'].items():
        seed,cond,method=key.split('_')
        a=[t for t in train if t['seed']==int(seed) and t['arm']==cond and t['method']==method]
        for init,stats0 in info.items():
            g=np.array([t['grad'] for t in a if init=='pooled' or init==t['init']])
            assert np.isfinite(g).all() and len(g)==stats0['steps'] and (g>1).sum()==stats0['gt1']
            np.testing.assert_allclose([g.max(),*np.percentile(g,[50,95,99])],[stats0[k] for k in ['maximum','q50','q95','q99']])
    print('PASS',len(rows),'paired scores',len(train),'raw training norms',len(E),'models')
if __name__=='__main__':
    if len(sys.argv)>1:collect(Path(sys.argv[1]))
    check()
