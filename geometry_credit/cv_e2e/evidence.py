"""Pack summaries and independently verify paired results without importing torch."""
from pathlib import Path
import sys,csv,json,hashlib,shutil
import numpy as np
here=Path(__file__).resolve().parent
ev=here/'evidence'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def mapsha(d):
    return {p.relative_to(d).as_posix():sha(p) for p in sorted(d.rglob('*')) if p.is_file() and p!=d/'index.json'}
def pack(src):
    ev.mkdir(exist_ok=False)
    for k in ['training','validation','prediction','audit','hull','pool']:
        d=src/k
        assert mapsha_files(d)==load(d/'manifest.json')['sha']
        (ev/k).mkdir()
        for p in d.iterdir():
            if p.suffix in ['.json','.csv','.jsonl'] or p.name=='valid.npz':
                shutil.copyfile(p,ev/k/p.name)
    shutil.copyfile(src/'hull_freeze.json',ev/'hull_freeze.json')
    (ev/'index.json').write_text(json.dumps(mapsha(ev),indent=1))
def mapsha_files(d):
    return {p.name:sha(p) for p in d.iterdir() if p.name!='manifest.json'}
def check():
    assert mapsha(ev)==load(ev/'index.json')
    for k in ['training','validation','prediction','audit','hull','pool']:
        d=ev/k
        stored=load(d/'manifest.json')['sha']
        for name,h in mapsha_files(d).items(): assert stored[name]==h
    assert sha(ev/'validation'/'lock.json')==load(ev/'prediction'/'open.json')['lock']
    def close(a,b):np.testing.assert_allclose(a,b,atol=1.e-11,rtol=1.e-11)
    with (ev/'audit'/'tasks.csv').open() as f: rows=list(csv.DictReader(f))
    summary=load(ev/'audit'/'summary.json')
    rng=np.random.default_rng(1218131)
    ix=np.hstack([rng.integers(start,start+128,size=(5000,128)) for start in (0,128)])
    def ci(v):return [v.mean(),*np.percentile(v[ix].mean(1),[2.5,97.5])]
    t={}
    for name,means in summary['means'].items():
        arr=[v for v in rows if v['controller']==name]
        assert [int(v['task']) for v in arr]==list(range(256))
        for field,val in means.items():
            a=np.array([float(r[field]) for r in arr])
            t[name,field]=a
            close(a.mean(),val)
        close(t[name,'W32'],t[name,'B']+(t[name,'A']+31*t[name,'C'])/32)
    with (ev/'hull'/'hull.csv').open() as f: bound=list(csv.DictReader(f))
    hs=load(ev/'hull'/'summary.json')['scores']
    for seed,metrics in summary['primary'].items():
        f=seed+'_Full_S1'
        r=seed+'_Reset_S0'
        for key in ['A','C','W32','U32','W8','B']:
            close(ci(t[r,key]-t[f,key]),metrics[key])
        for q in ['lower','upper']:
            v=np.array([float(a[q]) for a in bound if a['seed']==seed])
            close(ci(v-t[f,'W32']),hs[seed][q+'_diff'])
    with (ev/'pool'/'tasks.csv').open() as f: pool=list(csv.DictReader(f))
    ps=load(ev/'pool'/'summary.json')
    for key,data in summary['sensitivity'].items():
        for metric in data['soft']:
            ds=t[key+'_S0',metric]-t[key+'_S1',metric]
            dh=t[key+'_H0',metric]-t[key+'_H1',metric]
            for lab,z in [('soft',ds),('hard',dh),('interaction',ds-dh)]:close(ci(z),data[lab][metric])
        upper={}
        for arm in ['S0','S1','H0','H1']:
            a=[v for v in pool if v['controller']==key and v['arm']==arm]
            upper[arm]=np.array([float(v['U']) for v in a])
            lower=np.array([float(v['L']) for v in a])
            close([float(v['W']) for v in a],t[key+'_'+arm,'W32'])
            assert (lower<=upper[arm]+1.e-10).all()
            assert (lower<=t[key+'_'+arm,'W32']+1.e-10).all()
        close(ci(upper['S0']-upper['S1']-upper['H0']+upper['H1']),ps[key]['I']['U'])
    print('PASS',len(rows),'paired prediction rows,',len(bound),'hull pairs,',len(pool),'post hoc rows')
if __name__=='__main__':
    if len(sys.argv)>1: pack(Path(sys.argv[1]))
    check()
