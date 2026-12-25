"""Reproduce interval endpoints by bootstrap frequency weights, not indexed score matrices."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from pathlib import Path
import sys, json, hashlib
def read(f):return json.loads(f.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(O):
    root=O/'confirm'
    a=read(root/'audit.json')
    assert all(sha(root/name)==digest for name,digest in a['hashes'].items())
    stats=read(root/'summary.json')
    raw=read(root/'scores.json')
    rng=np.random.default_rng(1217301)
    w=[]
    for _ in range(2):
        sampled=rng.integers(128,size=(4000,128))
        w.append(np.array([np.bincount(row,minlength=128) for row in sampled],float))
    W=np.hstack(w)/256
    assert np.all(W[:,:128].sum(1)==.5)
    choices=read(O/'select'/'lock.json')['choices']
    n=0
    maximum=0.
    primary=[]
    with np.load(root/'paired.npz') as data:
        for key,records in stats['contrasts'].items():
            for label,table in records.items():
                if label in ('second_step','median_batch_ms'):continue
                left='reset-mu' if label=='same' else ('off-mu' if label=='off' else 'reset-'+choices[key][{'best':'combined','fixed':'fixed'}.get(label,'dynamic')])
                right='full-'+choices[key]['dynamic'] if label=='dynamic_pair' else 'full-mu'
                for metric,row in table.items():
                    d=data['/'.join((key,left,right,metric))]
                    if metric=='s100':
                        d=np.subtract(raw[key][left],raw[key][right])
                    ordered=np.sort(W@d)
                    for name,q in (('ci95',.025),('family',.025/8)):
                        pair=np.interp([q*3999,(1-q)*3999],np.arange(4000),ordered)
                        maximum=max(maximum,float(np.max(np.abs(pair-row[name]))),abs(float(d.mean())-row['mean']))
                        n+=1
                        if key.split('/')[1]=='128' and name=='family' and label in ('same','best') and metric=='s100':
                            primary.append((key,label,bool(pair[0]>0)))
    assert maximum<1e-10 and len(primary)==8 and sum(x[2] for x in primary)==stats['primary_positive']
    result=dict(interval_count=n,max_difference=maximum,primary=primary,hash=sha(root/'summary.json'),script=sha(Path(__file__)))
    with (root/'interval_check.json').open('x') as f:json.dump(result,f,indent=1)
    print(result)
if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))
