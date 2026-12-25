"""Portable evidence check without weights or image access."""
from audit_vision import *
from audit_semantic import assess
import shutil
E=HERE/'evidence'
def collect():
    E.mkdir(exist_ok=False)
    for sub in [ROOT,ROOT/'semantic']:
        d=E if sub==ROOT else E/'semantic'
        d.mkdir(exist_ok=True)
        for f in sub.iterdir():
            if f.name=='semantic':continue
            if f.is_dir():
                verify(f)
                (d/f.name).mkdir(exist_ok=False)
                for p in f.iterdir():
                    if p.suffix in ['.json','.jsonl','.csv'] or p.name=='tasks.npz':
                        shutil.copyfile(p,d/f.name/p.name)
            elif f.suffix=='.json':shutil.copyfile(f,d/f.name)
    write(E/'index.json',{f.relative_to(E).as_posix():sha(f) for f in E.rglob('*') if f.is_file()})
def check():
    if (E/'tail').exists():
        assert verify(E/'tail')==sha(E/'tail'/'manifest.json')
        assert get(E/'tail'/'freeze.json')['source']==sha(E/'audit'/'manifest.json')
        for k,h in get(E/'tail'/'freeze.json')['code'].items():assert sha(HERE/k)==h
        with (E/'tail'/'counts.csv').open() as f:counts=list(csv.DictReader(f))
        for k,t in get(E/'tail'/'summary.json').items():
            subset=[r for r in counts if r['model']==k]
            assert len(subset)==256 and sum(int(a['count'])==0 for a in subset)==t['none']
            assert sum(float(a['nmse'])>=.01 and int(a['count'])>0 for a in subset)==t['lost']
    for name,h in get(E/'index.json').items():assert sha(E/name)==h
    for p in E.rglob('manifest.json'):
        for k,h in files(p.parent).items():assert h==get(p)['sha'][k]
    for name in ['features','test_features','preflight','probe','readout','semantic']:
        f=get(E/name/'freeze.json')
        for key,h in f.get('code',f.get('sha',{})).items():assert sha(HERE/key)==h
    tests=get(E/'test_features'/'freeze.json')
    for sub in [E,E/'semantic']:
        semantic=sub!=E
        lock=get(sub/'validation'/'lock.json')
        assert lock['utc']<tests['utc']
        for name,h in lock['sha'].items():assert sha(HERE/name)==h
        summary=get(sub/'audit'/'summary.json')
        pairs={}
        for geo in GEOS:
            for arm in ARMS:
                name=geo+'_'+arm
                t=log(sub/name/'steps.jsonl')
                for x in t:
                    key=x['seed'],x['step']
                    assert pairs.setdefault(key,x['input_hash'])==x['input_hash']
                with np.load(sub/('dev_'+name)/'tasks.npz') as f:
                    for seed in SEEDS:
                        key=f'{name}_{seed}'
                        info=lock['models'][key]
                        assert info['fn']==min(info['all'],key=lambda n:np.mean(f[n]))
                        g=np.array([u['grad'] for u in t if u['seed']==seed])
                        v=summary['training'][key]['all']
                        assert v['over']==(g>1).sum() and v['n']==len(g) and np.isfinite(g).all()
                        np.testing.assert_allclose(np.percentile(g,95),v['p95'])
        with (sub/'audit'/'tasks.csv').open() as f:rows=list(csv.DictReader(f))
        re={}
        if semantic:
            for k,v in summary['accuracy'].items():
                re[k]=np.array([float(r['accuracy']) for r in rows if r['model']==k])
                assert len(re[k])==256
                np.testing.assert_allclose(re[k].mean(),v)
            ci=assess(re)
            table=summary['differences']
        else:
            for k,fields in summary['means'].items():
                re[k]={}
                for field,x in fields.items():
                    data=np.array([float(r['value']) for r in rows if r['model']==k and r['metric']==field])
                    assert len(data)==256
                    np.testing.assert_allclose(data.mean(),x)
                    re[k][field]=data
            ci=stats(re)
            table=summary['comparisons']
        for k,v in ci.items():
            for n,result in v.items():np.testing.assert_allclose(result,table[k][n])
        print('PASS',sub.name,len(lock['models']),'models',len(pairs),'unique training batches',len(rows),'metric rows')
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='collect':collect()
    check()
