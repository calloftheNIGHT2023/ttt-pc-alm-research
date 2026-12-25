from common import *
import csv,io
def export():
    freeze()
    hashes={k:verify(R/k) for k in ['pre','train','bench','support','pred','scores','verify']}
    hashes.update(export=sha(Path(__file__)))
    files={}
    for name in ['pre/checks.json','pre/freeze.json','verify/review.json','scores/results.json','bench/bench.json','support/meta.json']:
        files[Path(name).name]=(R/name).read_bytes()
    rec=get(R/'scores'/'results.json');t=get(R/'bench'/'bench.json')
    aux=get(R/'train'/'training.json')['fits']
    rows=[];means=[];tests=[]
    for n in METHODS:
        p=[rec['rows'][f'{n}_{s}'] for s in SEEDS]
        for j,k in enumerate(K):
            q=[r['rows'][j] for r in p]
            for s,r in zip(SEEDS,q):
                key=f'{n}_{s}'
                lo,med,hi=t['us'][f'{key}_{k}']
                rows.append(dict(method=n,seed=s,prefix=k,rmse_cm=r['rmse']*100,mae_cm=r['mae']*100,p99_cm=r['p99']*100,mse=r['mse'],
                    us10=lo,us50=med,us90=hi,train_seconds=aux.get(key,{}).get('sec',''),**{v:100*np.sqrt(w) for v,w in zip(ROUTES,r['route_mse'])}))
            def avg(key):return float(np.mean([z[key] for z in q]))
            means.append(dict(method=n,prefix=k,rmse_cm=100*np.sqrt(avg('mse')),mae_cm=100*avg('mae'),p99_cm=100*avg('p99'),mse=avg('mse'),us=avg('us')))
        for s in SEEDS:
            for name in ['Compact','Transfer','PC']:
                z=rec['pairs'][f'{name}_vs_{n}_{s}']
                tests.append(dict(candidate=name,reference=n,seed=s,delta_mse=z['diff'][0],lo=z['diff'][1],hi=z['diff'][2],
                     relative_pct=z['relative'][0]*100,rel_lo=z['relative'][1]*100,rel_hi=z['relative'][2]*100,time_ratio=z['time_ratio']))
    for filename,tab in [('curves.csv',rows),('table.csv',means),('pairs.csv',tests)]:
        buf=io.StringIO(newline='')
        w=csv.DictWriter(buf,fieldnames=list(tab[0]),lineterminator='\n')
        w.writeheader();w.writerows(tab)
        files[filename]=buf.getvalue().encode()
    d=H/'evidence'
    if d.exists():
        verify(d)
        assert hashes==get(d/'chain.json')
        for f,v in files.items():assert (d/f).read_bytes()==v
    else:
        d.mkdir()
        for filename,v in files.items():
            with (d/filename).open('xb') as f:f.write(v)
        write(d/'chain.json',hashes)
        seal(d)
    print(verify(d))
if __name__=='__main__':export()
