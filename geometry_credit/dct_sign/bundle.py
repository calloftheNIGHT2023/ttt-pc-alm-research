"""Collect once from an original run, or verify the evidence without torch or images."""
from blocks import *
from audit_dct import totals,average,sampling,compare,pack,unpack
import csv,math,shutil
E=HERE/'evidence'
def collect():
    assert not E.exists()
    for p in ROOT.iterdir():
        if p.is_dir():verify(p)
    E.mkdir()
    for p in ROOT.glob('*/*'):
        if p.suffix in ('.json','.jsonl','.csv','.bin') or p.name=='tasks.npz':
            q=E/p.relative_to(ROOT)
            q.parent.mkdir(exist_ok=True)
            shutil.copyfile(p,q)
    # Keep only the sufficient predictions and sign indicators for the coding check.
    y=np.load(ROOT/'queries'/'answers.npy')
    z={'ok':y!=0,'truth':y[y!=0]>0}
    for arm in ARMS:
        with np.load(ROOT/('test_'+arm)/'pred.npz') as a:
            for seed in SEEDS:
                k=f'{arm}_{seed}'
                z[k]=a[k][y!=0]
    np.savez_compressed(E/'symbol_scores.npz',**z)
    write(E/'index.json',dict(utc=now(),sha={p.relative_to(E).as_posix():sha(p) for p in sorted(E.rglob('*')) if p.is_file()},
           code={p.name:sha(p) for p in HERE.glob('*.py')}))
def check():
    def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
    index=get(E/'index.json')
    assert index['sha']=={p.relative_to(E).as_posix():sha(p) for p in E.rglob('*') if p.is_file() and p!=E/'index.json'}
    for k,h in index['code'].items():assert sha(HERE/k)==h
    for d in E.iterdir():
        if not d.is_dir():continue
        dig=get(d/'manifest.json')['sha']
        for n,h in files(d).items():assert dig[n]==h
        if (d/'freeze.json').exists():
            rec=get(d/'freeze.json')
            for k,h in rec.get('sha',rec.get('src',{})).items():assert sha(HERE/k)==h
            for k,h in rec.get('parents',{}).items():assert sha(E/k/'manifest.json')==h
    sel=get(E/'lock'/'selection.json')
    q=get(E/'queries'/'freeze.json')
    assert q['utc']>sel['utc'] and q['lock']==sha(E/'lock'/'selection.json')
    for k,h in sel['sha'].items():assert sha(HERE/k)==h
    for k,h in sel['parents'].items():assert sha(E/k/'manifest.json')==h
    s=get(E/'audit'/'summary.json')
    for k,h in s['hashes'].items():assert sha(E/k/'manifest.json')==h
    pairs={};steps=0
    for arm in ARMS:
        for seed in SEEDS:
            m=sel['models'][f'{arm}_{seed}']
            assert min(m['scores'],key=m['scores'].get)==m['name']
            assert get(E/arm/'manifest.json')['sha'][m['name']]==m['sha']
        hist=[json.loads(line) for line in (E/arm/'steps.jsonl').read_bytes().splitlines()]
        assert len(hist)==s['train'][arm]['steps']==len(inits(arm))*2*96
        steps+=len(hist)
        assert sum(h['norm']>1 for h in hist)==s['train'][arm]['over']
        for h in hist:
            assert abs(math.hypot(*h['g'])-h['norm'])<1e-10
            assert pairs.setdefault((h['seed'],h['j']),h['hash'])==h['hash']
    assert len(pairs)==192 and steps==2112
    rows={}
    with open(E/'audit'/'tasks.csv',newline='') as f:
        data=csv.reader(f);next(data)
        for name,i,*v in data:
            a=rows.setdefault(name,[])
            assert len(a)==int(i)
            a.append(list(map(float,v)))
    rows={k:np.asarray(v) for k,v in rows.items()}
    for k,a in rows.items():
        assert a.shape==(2048,4) and a[:,0].sum()==s['count']
        eq(average(a),s['means'][k])
    with np.load(E/'symbol_scores.npz') as u:
        Y=np.zeros(u['ok'].shape)
        Y[u['ok']]=np.where(u['truth'],1,-1)
        for k,c in s['coding'].items():
            code,n=pack(u[k],u['truth'])
            assert n==c[0] and code==(E/'audit'/(k+'.bin')).read_bytes()
            assert np.array_equal(unpack(u[k],code),u['truth'])
            p=np.full_like(Y,.5);p[u['ok']]=u[k]
            eq(totals(p,Y)[0][:,:3],rows[k][:,:3])
    ix=sampling()
    for k,v in compare(rows,ix,just_bits=True).items():eq(v,s['comparisons'][k][0])
    for stage in ['hard','bridge','pool','matched']:
        d=E/(stage+'_audit')
        j=get(d/'summary.json')
        assert j['src']==sha(E/stage/'manifest.json')
        if stage=='hard':
            for geom,a in j['results'].items():
                assert a['checks']==a['low']['chains']+a['high']['chains']
                assert a['mismatches']==0 and a['exits']==a['low']['chains']
                for g in ['low','high','fixed','all']:
                    for c in ['Full','Reset','Shuffle']:
                        m=a[g][c]
                        assert a[g]['Reset']['miss']-m['miss']==m['fixed']-m['broken']
            continue
        with np.load(d/'tasks.npz') as z:
            for k,a in z.items():
                if stage=='bridge':
                    arm,seed,name=k.split('_')
                    eq(average(a),j['results'][arm+'_'+seed][name]['means'])
                    if name in ('softFull','softReset'):
                        eq(a,rows[arm+'_'+seed+('_path' if name=='softReset' else '')])
                if stage=='pool':
                    eq(a[:,1]-a[:,2]-a[:,3]+a[:,4],a[:,5])
                    eq(a[:,5],rows[k][:,1])
                    eq(a[:,1:].sum(0)/s['count'],[j['results'][k][n] for n in ['U','S','J','C','L','equal']])
                if stage=='matched':eq(average(a),j['means'][k])
    print('PASS',len(index['sha']),'files,',steps,'train steps,',len(s['coding']),'coding streams,',len(rows),'series,',s['count'],'signs')
if __name__=='__main__':
    if sys.argv[1:]==['collect']:collect()
    check()
