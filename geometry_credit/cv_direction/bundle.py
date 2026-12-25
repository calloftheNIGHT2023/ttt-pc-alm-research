"""Verify the portable tables and all available evidence without models or image data."""
from score_signed import *
from score_closed import evaluate_closed,sample,compare
import shutil
E=HERE/'evidence'
def collect():
    E.mkdir(exist_ok=False)
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir():continue
        verify(d)
        (E/d.name).mkdir()
        for f in d.iterdir():
            if f.suffix in {'.json','.jsonl','.csv'} or f.name in {'scores.npz','closed.npz','val.npz'}:
                shutil.copyfile(f,E/d.name/f.name)
    write(E/'index.json',dict(files={f.relative_to(E).as_posix():sha(f) for f in E.rglob('*') if f.is_file()},
          scripts={f.name:sha(f) for f in HERE.glob('*.py')}))
def readcsv(name):
    with (E/name/'tasks.csv').open(newline='') as f:return list(csv.DictReader(f))
def check():
    info=get(E/'index.json')
    for n,h in info['files'].items():assert sha(E/n)==h,n
    for n,h in info['scripts'].items():assert sha(HERE/n)==h,n
    for path in E.glob('*/manifest.json'):
        meta=get(path)['sha']
        for k,v in files(path.parent).items():assert meta[k]==v
    for path in E.glob('*/freeze.json'):
        obj=get(path)
        for k,h in obj.get('code',obj.get('sha',{})).items():assert sha(HERE/k)==h,k
    main=get(E/'audit'/'summary.json')
    lock=get(E/'lock'/'lock.json')
    for key,h in lock['code'].items():assert sha(HERE/key)==h
    for s in [main['hashes'],get(E/'audit_attr'/'summary.json')['sources'],get(E/'audit_closed'/'summary.json')['sources']]:
        for k,h in s.items():assert sha(E/k/'manifest.json')==h
    for geo in GEOS:
        opened=get(E/('test_'+geo)/'open.json')
        assert opened['lock']==sha(E/'lock'/'lock.json') and opened['utc']>lock['utc']
        with np.load(E/'lock'/'closed.npz') as z:
            val=z[geo].mean(0)
            cfg=lock['closed'][geo]
            assert val.size==108 and val.max()==val[cfg['index']]
            assert list(cfg['choices'])[cfg['index']]==cfg['choice']
            np.testing.assert_allclose(val,list(cfg['choices'].values()))
    paired={};n=0
    for key,record in main['train'].items():
        a,b=key.rsplit('_',1)
        history=[json.loads(line) for line in (E/a/'steps.jsonl').read_bytes().splitlines()]
        hist=[h for h in history if h['seed']==int(b)]
        assert len(hist)==record['n']==384 and not record['failures']
        n+=len(hist)
        assert len({(h['init'],h['step']) for h in hist})==384
        for h in hist:
            idx=int(b),h['step']
            assert paired.setdefault(idx,h['input_hash'])==h['input_hash']
        grads=np.array([h['grad'] for h in hist])
        assert (grads>1).sum()==record['over']
        np.testing.assert_allclose(grads,np.hypot([h['table'] for h in hist],np.linalg.norm([h['phi'] for h in hist],axis=1)),rtol=5e-6)
        np.testing.assert_allclose([grads.max(),np.quantile(grads,.95)],[record['maximum'],record['p95']])
        item=lock['picks'][key]
        assert item['hash']==get(E/a/'manifest.json')['sha'][item['file']]
        with np.load(E/('valid_'+a)/'scores.npz') as z:
            candidates={f:z[f].mean(0) for f in item['all']}
            for f,v in candidates.items():np.testing.assert_allclose(v,item['all'][f])
            assert min(candidates,key=lambda f:(-candidates[f][0],candidates[f][1]))==item['file']==record['file']
    assert len(paired)==main['unique_train']==384
    rows={}
    for r in readcsv('audit'):
        line=rows.setdefault(r['model'],[])
        assert len(line)==int(r['task'])
        line.append(float(r['accuracy']))
    assert set(rows)==set(main['means'])
    for k,y in rows.items():
        assert len(y)==256 and np.mean(y)==main['means'][k]
        rows[k]=np.array(y)
    for k,d in stats(rows).items():
        for name,item in d.items():np.testing.assert_allclose(item,main['comparisons'][k][name])
    ix=sample()
    attr=get(E/'audit_attr'/'summary.json')['details']
    attrib=readcsv('audit_attr')
    for key,v in attr.items():
        for suffix,entry in v['comparison'].items():
            t=[r for r in attrib if r['full']==key and r['variant']==suffix]
            assert [int(r['task']) for r in t]==list(range(256))
            x,y=[np.array([float(r[a]) for r in t]) for a in ['full_accuracy','variant_accuracy']]
            assert np.array_equal(x,rows[key]) and y.mean()==entry['acc']
            np.testing.assert_allclose(compare(x,y,ix),entry['diff'])
            assert int(64*(x-y).sum())==entry['fixed']-entry['broken']
    evaluate_closed(E)
    hist=[json.loads(r) for r in (E/'learned_closed'/'steps.jsonl').read_bytes().splitlines()]
    assert len(hist)==768
    for h in hist:assert paired[int(h['key'].split('_')[1]),h['step']]==h['input_hash']
    post=readcsv('audit_closed')
    for key,v in get(E/'audit_closed'/'summary.json')['details'].items():
        t=[r for r in post if r['model']==key]
        assert [int(r['task']) for r in t]==list(range(256))
        s,b=key.split('_')
        p=np.array([float(r['learned']) for r in t])
        assert p.mean()==v['acc']
        q,g,r=[rows[a] for a in [s+'_Full_'+b,s+'_closed',s+'_Direct_'+b]]
        for name,x,y in [('full_vs_fit',q,p),('fit_vs_grid',p,g),('direct_vs_fit',r,p)]:np.testing.assert_allclose(compare(x,y,ix),v[name])
    sep=get(E/'separation'/'checks.json')
    assert sep['Full']['correct']==[64,32] and sep['Reset']['correct']==sep['Direct']['correct']==[32,64]
    for name,v in main['checks'].items():assert np.max(v)<1.e-9,name
    print('PASS',len(info['files']),'files',n,'matched updates',len(rows),'task vectors',len(post),'learned closed rows')
if __name__=='__main__':
    if sys.argv[1:]==['collect']:collect()
    check()
