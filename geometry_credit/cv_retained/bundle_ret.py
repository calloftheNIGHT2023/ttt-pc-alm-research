"""Portable audit of the three experiments. No images, torch or checkpoint required."""
from audit_ret import *
import shutil
E=HERE/'evidence'
def collect():
    E.mkdir(exist_ok=False)
    for n,d in [('side',ROOT),('odds',Path(os.environ['ODDS_ROOT'])),('joint',Path(os.environ['JOINT_ROOT']))]:
        e=E/n
        e.mkdir()
        for a in d.iterdir():
            if not a.is_dir() or a.name=='images':continue
            verify(a)
            dest=e/a.name
            dest.mkdir()
            for f in a.iterdir():
                if f.suffix in ['.json','.jsonl','.csv'] or f.name=='scores.npz':shutil.copyfile(f,dest/f.name)
    write(E/'index.json',dict(files={f.relative_to(E).as_posix():sha(f) for f in E.rglob('*') if f.is_file()},
            scripts={f.name:sha(f) for f in HERE.glob('*.py')}))
def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))
def read(d):
    rows={}
    for r in csvrows(d/'tasks.csv'):
        key=r['model'];x=rows.setdefault(key,[])
        assert int(r['task'])==len(x)
        x.append([float(r['accuracy']),float(r['loss'])])
    assert all(len(x)==256 for x in rows.values())
    return {k:np.array(t) for k,t in rows.items()}
def check():
    info=get(E/'index.json')
    for k,h in info['files'].items():assert sha(E/k)==h,k
    for k,h in info['scripts'].items():assert sha(HERE/k)==h
    for f in E.glob('*/*/manifest.json'):
        for k,h in files(f.parent).items():assert h==get(f)['sha'][k]
    for f in E.glob('*/*/freeze.json'):
        for k,h in get(f).get('sha',{}).items():assert sha(HERE/k)==h,k
    paired={};nt=0
    for n in ['side','odds','joint']:
        d=E/n
        s=get(d/'audit'/'summary.json')
        sel=get(d/'lock'/'selection.json')
        for k,v in sel['sha'].items():assert sha(HERE/k)==v
        for k,h in s['sha'].items():assert sha(d/k/'manifest.json')==h
        assert max(s['errors'].values())<1.e-8
        if n!='joint':assert sel['utc']<get(d/'queries'/'open.json')['utc']
        else:assert sel['query']==sha(E/'odds'/'queries'/'manifest.json')
        if n=='side':
            for k,it in sel['models'].items():
                arm=k.split('_')[0]
                assert it['sha']==get(d/arm/'manifest.json')['sha'][it['file']]
                with np.load(d/('valid_'+arm)/'scores.npz') as z:
                    v={name:z[name].mean(0) for name in it['all']}
                    for name,p in v.items():np.testing.assert_allclose(p,it['all'][name])
                    assert min(v,key=lambda f:(-v[f][0],v[f][1]))==it['file']
            signs=get(d/'sign'/'summary.json')
            for k,res in signs.items():
                assert res['constructed']==256 and res['max_error']<1.e-9
                assert all(r['aligned']=='True' for r in csvrows(d/'sign'/(k+'.csv')))
        for f in d.glob('*/*.jsonl'):
            logs=[json.loads(x) for x in f.read_bytes().splitlines()]
            for r in logs:
                j=(int(n=='side'),r['seed'],r.get('step',r.get('j')))
                h=r.get('input_hash',r.get('dig'))
                assert h==paired.setdefault(j,h)
                if n=='side':
                    np.testing.assert_allclose(math.hypot(*r['norms'].values()),r['grad'])
            if n=='joint':
                assert len(logs)==192
                np.testing.assert_allclose(max(math.hypot(*x['norm'].values()) for x in logs),s['train'][f.parent.name]['maxgrad'])
            if n=='side':
                for seed in SEEDS:
                    g=np.array([r['grad'] for r in logs if r['seed']==seed])
                    v=s['train'][f'{f.parent.name}_{seed}']
                    assert len(g)==v['n'] and g.max()==v['maximum'] and (g>1).sum()==v['over']
        rng=np.random.default_rng(1218531 if n=='side' else 1218631)
        ix=np.hstack([rng.integers(i,i+128,(5000,128)) for i in (0,128)])
        rows=read(d/'audit')
        nt+=len(rows)
        for k,a in rows.items():np.testing.assert_allclose(a.mean(0),s['means'][k])
        def check_pair(v,p,q):
            for i,m in enumerate(['delta','loss']):np.testing.assert_allclose(ci(p[:,i]-q[:,i],ix),v[m],atol=1.e-12)
            assert v['fixed']-v['broken']==int(64*(p[:,0]-q[:,0]).sum())
        for k,dd in s['comparisons'].items():
            for m,v in dd.items():check_pair(v,rows[k],rows[m])
        if n!='side':
            im=get(d/'image_audit'/'summary.json')
            assert im['images']==sha(d/'images_rank'/'manifest.json')
            cp=csvrows(d/'images_rank'/'cert.csv')
            ir=read(d/'image_audit')
            for k,v in im['details'].items():
                a=[r for r in cp if r['model']==k]
                assert len(a)==256
                for col,stats in v['cert'].items():
                    ar=[float(r[col]) for r in a]
                    np.testing.assert_allclose([min(ar),np.median(ar),max(ar)],stats)
                check_pair(v,rows[k+('_cred' if n=='odds' else '')],ir[k])
        print(n,len(rows),'methods/ablations',len(rows)*256,'task scores')
    assert len(paired)==576
    print('PASS',len(info['files']),'files',nt*256,'task scores',len(paired),'training batches')
if __name__=='__main__':
    if sys.argv[1:]==['collect']:collect()
    check()
