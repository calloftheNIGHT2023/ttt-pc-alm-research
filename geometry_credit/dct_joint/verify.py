"""Verify compact evidence in a fresh process without torch or source images."""
from settings import *
from audit_dct import pack,unpack
from score import FIELDS,sampling
import math,shutil
E=DIR/'evidence'
def collect():
    assert not E.exists()
    for d in OUT.iterdir():
        if d.is_dir():verify(d)
    E.mkdir()
    for p in OUT.glob('*/*'):
        if p.suffix not in ['.json','.jsonl','.bin','.csv','.pt'] and p.name not in ['rows.npz','symbols.npz']:continue
        q=E/p.relative_to(OUT)
        q.parent.mkdir(exist_ok=True)
        shutil.copyfile(p,q)
    write(E/'index.json',dict(utc=now(),sha={p.relative_to(E).as_posix():sha(p) for p in sorted(E.rglob('*')) if p.is_file()},
          code={p.name:sha(p) for p in DIR.glob('*.py')}))
def check():
    def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=0.)
    index=get(E/'index.json')
    assert index['sha']=={p.relative_to(E).as_posix():sha(p) for p in E.rglob('*') if p.is_file() and p!=E/'index.json'}
    for n,h in index['code'].items():assert sha(DIR/n)==h
    assert get(E/'pre'/'freeze.json')['sha']==sources()
    for d in E.iterdir():
        if d.is_dir():
            m=get(d/'manifest.json')['sha']
            for k,h in files(d).items():assert m[k]==h
    sel=get(E/'lock'/'selection.json')
    for k,v in sel['sha'].items():assert sha(DIR/k)==v
    q=get(E/'queries'/'freeze.json')
    assert q['parent']==sha(E/'lock'/'manifest.json') and q['utc']>sel['utc']
    r=get(E/'replay'/'checks.json')
    assert max(r['errors'].values())<1e-7
    a=get(E/'audit'/'summary.json')
    assert a['input']==sha(E/'queries'/'manifest.json') and a['replay']==sha(E/'replay'/'manifest.json')
    assert a['fields']==FIELDS
    batches={};nstep=0
    for arm in ALL:
        assert verify(E/arm)==sel['train'][arm]
        assert sha(E/('test_'+arm)/'manifest.json')==r['parents'][arm]
        assert get(E/arm/'freeze.json')['pre']==sel['parent']==verify(E/'pre')
        hist=list(map(json.loads,(E/arm/'steps.jsonl').read_bytes().splitlines()))
        assert len(hist)==sel['stats'][arm]['steps']==len(list(names(arm)))*96
        for seed,init,k in names(arm):
            assert sha(E/arm/(k+'.pt'))==sel['records'][k]['hash']
            sub=[v for v in hist if v['key']==k]
            assert [z['j'] for z in sub]==list(range(1,97))
            for row in sub:
                pair=seed,row['j']
                assert batches.setdefault(pair,row['batch'])==row['batch']
                assert abs(row['norm']-math.hypot(*row['gs']))<1e-10
                nstep+=1
    assert len(batches)==192 and nstep==2880
    with np.load(E/'audit'/'rows.npz') as z:rows=dict(z)
    with np.load(E/'audit'/'symbols.npz') as z:
        ok=z['ok'];truth=z['truth']
        assert ok.sum()==a['n']
        for k,n in a['coding'].items():
            p=z[k]
            buf,count=pack(p,truth)
            assert buf==(E/'audit'/(k+'.bin')).read_bytes() and count==n
            assert np.array_equal(unpack(p,buf),truth)
            u=np.zeros_like(ok,dtype=float)
            u[ok]=-np.log2(np.where(truth,p,1-p))
            eq(rows[k][:,1],u.sum(1))
            u[ok]=(p>=.5)!=truth
            eq(rows[k][:,2],u.sum(1))
    ix=sampling()
    den=ok.sum(1)[ix].sum(1)
    for seed in SEEDS:
        armrows={}
        for arm in ALL:
            keys=[k for s,i,k in names(arm) if s==seed]
            assert min(keys,key=lambda k:sel['records'][k]['loss'])==sel['win'][f'{arm}_{seed}']
            for swap in (['']+SWAPS if arm=='Joint' else ['']):
                name=arm+('To'+swap if swap else '')
                values=[rows[k+('_'+swap if swap else '')] for k in keys]
                m=sum(values)/len(keys)
                armrows[name]=m
                s=a['results'][f'{name}/{seed}']
                for field in ['bits','err','p100','mix','U100','Jchain','Jtime','Jpost','collapse25']:
                    eq(s[field],m[:,FIELDS.index(field)].sum()/a['n'])
                if arm=='Joint' and swap in ['Full','Diag']:
                    eq(m[:,FIELDS.index('p4')],armrows[arm][:,FIELDS.index('p4')])
        for k,v in armrows.items():
            if k=='Joint':continue
            diff=v[:,1]-armrows['Joint'][:,1]
            vals=np.concatenate([diff[b].sum(1) for b in np.array_split(ix,32)])/den
            eq(a['contrasts'][f'{seed}/{k}/bits'],[diff.sum()/a['n'],*np.quantile(vals,[.025,.975])])
    print('PASS',len(index['sha']),'files',nstep,'updates',len(rows),'series',len(a['coding']),'coded streams',a['n'],'signs')
if __name__=='__main__':
    if sys.argv[1:]==['collect']:collect()
    check()
