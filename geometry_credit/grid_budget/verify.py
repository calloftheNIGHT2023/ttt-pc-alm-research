from grid import *
import shutil,csv,math
E=DIR/'evidence'
def collect():
    assert not E.exists()
    for d in R.rglob('manifest.json'):verify(d.parent)
    E.mkdir()
    for p in R.rglob('*'):
        if not p.is_file() or (p.suffix not in ['.pt','.csv','.json','.jsonl'] and p.name!='rows.npz'):continue
        q=E/p.relative_to(R);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    write(E/'index.json',dict(utc=now(),sha={p.relative_to(E).as_posix():sha(p) for p in E.rglob('*') if p.is_file()},
          files={p.name:sha(p) for p in DIR.glob('*.py')}))
def check():
    def eq(a,b):np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0)
    index=get(E/'index.json')
    assert index['sha']=={p.relative_to(E).as_posix():sha(p) for p in E.rglob('*') if p.is_file() and p!=E/'index.json'}
    for n,h in index['files'].items():assert sha(DIR/n)==h
    for f in E.rglob('manifest.json'):
        dig=get(f)['sha']
        for n,h in files(f.parent).items():assert dig[n]==h
    assert get(E/'pre'/'plan.json')['sha']==frozen()
    sel=get(E/'lock'/'selection.json')
    for f,h in sel['sha'].items():assert sha(DIR/f)==h
    c=E/'confirm'
    for f,h in get(c/'plan.json')['sha'].items():assert sha(DIR/f)==h
    assert get(c/'plan.json')['parent']==verify(E/'audit')
    assert get(c/'lock.json')['utc']<get(c/'query'/'freeze.json')['utc']
    assert sel['utc']<get(E/'queries'/'freeze.json')['utc']
    assert verify(E/'lock')==get(E/'queries'/'freeze.json')['lock']
    ref={};cnt=0
    for a,h in get(c/'lock.json')['parents'].items():
        d=(E if a in ARMS else c)/a
        assert verify(d)==h
        records=list(map(json.loads,(d/('train.jsonl' if a in ARMS else 'steps.jsonl')).read_bytes().splitlines()))
        for t,s,k in jobs(a):
            rows=[r for r in records if r['key']==k]
            assert [v['j'] for v in rows]==list(range(1,65))
            for v in rows:
                assert ref.setdefault((s,v['j']),v['batch'])==v['batch']
                assert math.isfinite(v['norm']) and math.isfinite(v['loss']);cnt+=1
    assert cnt==1792 and len(ref)==128
    for stage,NX in [(E,512),(c,1024)]:
        S=get(stage/'audit'/'summary.json')
        with np.load(stage/'audit'/'rows.npz') as z:rows=dict(z)
        for k,m in S['means'].items():eq(m,rows[k].mean(1 if NX==512 else 0))
        g=np.random.default_rng(1219021)
        n=NX//2
        ix=np.hstack([g.integers(t,t+n,(5000,n),dtype=np.int32) for t in [0,n]])
        comp=S['contrasts' if NX==512 else 'pairs']
        for key,v in comp.items():
            task,seed,arm,last=key.split('/')
            base=f'{task}_{arm}_{seed}' if arm not in ['sumproduct','sensor','oracle'] else arm
            d=rows[base]-rows[f'{task}_PC_{seed}']
            x=d[K.index(int(last)),:,int(task=='I')] if NX==512 else d[:,int(last)]
            eq(v,[x.mean(),*np.quantile(x[ix].mean(1),[.025,.975])])
        print('PASS',NX,len(rows),'series',len(comp),'comparisons')
    A=get(E/'account'/'plan.json')
    for k,h in A['files'].items():assert sha(DIR/k)==h
    with open(E/'account'/'credit.csv') as f:
        for r in csv.DictReader(f):
            eq(float(r['alignment'])-float(r['cost']),float(r['reduction']))
    print('PASS',cnt,'train steps',len(index['sha']),'files')
if __name__=='__main__':
    if sys.argv[1:]==['collect']:collect()
    check()
