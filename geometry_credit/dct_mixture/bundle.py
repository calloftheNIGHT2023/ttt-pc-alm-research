"""Portable partial audit. Use collect only for a new original run without an evidence directory."""
from common import *
from metrics import FIELDS,draws
from audit_dct import pack,unpack
import csv,math,shutil
E=DIR/'evidence'
def collect():
    assert not E.exists()
    for d in OUT.iterdir():
        if d.is_dir():verify(d)
    E.mkdir()
    for p in OUT.glob('*/*'):
        if p.suffix not in ['.json','.csv','.bin','.jsonl'] and p.name!='rows.npz':continue
        q=E/p.relative_to(OUT)
        q.parent.mkdir(exist_ok=True)
        shutil.copyfile(p,q)
    c=get(OUT/'selection'/'lock.json')
    Y=np.load(OUT/'queries'/'answers.npy')
    z={'ok':Y!=0,'truth':Y[Y!=0]>0}
    for arm in ALL:
        for seed in SEEDS:
            k=c['win'][f'{arm}_{seed}']
            with np.load(OUT/('test_'+arm)/(k+'.npz')) as p:z[k]=p['p'][Y!=0]
    np.savez_compressed(E/'symbols.npz',**z)
    write(E/'index.json',dict(utc=now(),sha={p.relative_to(E).as_posix():sha(p) for p in sorted(E.rglob('*')) if p.is_file()},
          code={p.name:sha(p) for p in DIR.glob('*.py')}))
def check():
    def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
    index=get(E/'index.json')
    assert index['sha']=={p.relative_to(E).as_posix():sha(p) for p in E.rglob('*') if p.is_file() and p!=E/'index.json'}
    for k,h in index['code'].items():assert sha(DIR/k)==h
    assert get(E/'freeze'/'plan.json')['files']==source()
    for d in E.iterdir():
        if not d.is_dir():continue
        m=get(d/'manifest.json')['sha']
        for k,v in files(d).items():assert m[k]==v,(d,k)
    sel=get(E/'selection'/'lock.json')
    q=get(E/'queries'/'freeze.json')
    assert q['utc']>sel['utc'] and q['parent']==sha(E/'selection'/'manifest.json')
    for k,h in sel['sha'].items():assert sha(DIR/k)==h
    r=get(E/'replay'/'checks.json')
    assert max(r['errors'].values())<1e-7
    for k,h in r['parents'].items():assert sha(E/('test_'+k)/'manifest.json')==h
    s=get(E/'audit'/'summary.json')
    for k,h in s['parents'].items():assert sha(E/k/'manifest.json')==h
    assert s['fields']==FIELDS
    ref={}
    steps=0
    for arm in TRAIN:
        assert sha(E/arm/'manifest.json')==sel['train'][arm]
        hist=[json.loads(a) for a in (E/arm/'steps.jsonl').read_bytes().splitlines()]
        assert len(hist)==384
        for a in hist:
            assert abs(math.hypot(*a['g'])-a['norm'])<1.e-10
            assert ref.setdefault((a['seed'],a['j']),a['hash'])==a['hash']
            steps+=1
    assert len(ref)==192 and steps==1920
    with np.load(E/'audit'/'rows.npz') as z:rows=dict(z)
    for k,v in rows.items():
        assert v.shape==(2048,len(FIELDS)) and np.isfinite(v).all()
        d=v.sum(0)
        assert d[0]==s['n']
        for i,name in enumerate(FIELDS):
            den=1 if i==0 else 2048 if i==3 else d[0]
            eq(d[i]/den,s['means'][k][name])
    with np.load(E/'symbols.npz') as z:
        ok=z['ok'];truth=z['truth']
        assert ok.sum()==s['n']
        for k,n in s['coding'].items():
            p=z[k]
            buf,count=pack(p,truth)
            assert buf==(E/'audit'/(k+'.bin')).read_bytes() and count==n
            assert np.array_equal(unpack(p,buf),truth)
            e=np.zeros_like(ok,dtype=float)
            e[ok]=-np.log2(np.where(truth,p,1-p))
            eq(e.sum(1),rows[k][:,1])
            e[ok]=(p>=.5)!=truth
            eq(e.sum(1),rows[k][:,2])
    ix=draws()
    n=next(iter(rows.values()))[:,0]
    denom=n[ix].sum(1)
    for seed in SEEDS:
        av={}
        for arm in ALL:
            keys=[f'{arm}_{seed}_{i}' for i in modes(arm)]
            assert min(keys,key=lambda k:sel['records'][k]['loss'])==sel['win'][f'{arm}_{seed}']
            for fork in ['']+forks(arm):
                k=arm+('To'+fork if fork else '')
                av[k]=np.mean([rows[b+('_'+fork if fork else '')] for b in keys],0)
        for name,v in av.items():
            k=f'{seed}/vs/{name}'
            if k not in s['comparisons']:continue
            t=v[:,1]-av['Shared'][:,1]
            stat=np.concatenate([t[b].sum(1) for b in np.array_split(ix,20)])/denom
            eq([t.sum()/n.sum(),*np.percentile(stat,[2.5,97.5])],s['comparisons'][k])
    print('PASS',len(index['sha']),'files,',steps,'updates,',len(s['coding']),'coded streams,',len(rows),'series,',s['n'],'signs')
if __name__=='__main__':
    if sys.argv[1:]==['collect']:collect()
    check()
