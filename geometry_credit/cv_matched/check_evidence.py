"""Lightweight independent check of packaged scores. Requires NumPy only."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

E=Path(__file__).resolve().parent/'evidence'
def load(path):return json.loads((E/path).read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if not __debug__:raise RuntimeError('Use normal Python without -O')
    hashes=load('sha256.json')
    for path,h in hashes.items():
        assert digest(E/path)==h,path
    here=E.parent
    for stage in ['select','confirm']:
        audit=load(f'{stage}/audit.json')
        assert audit['audit']=='passed'
        assert digest(here/'audit.py')==audit['script']
        assert audit['hashes']['summary.json']==hashes[stage+'/summary.json']
        assert audit['selection_hash']==hashes['select/lock.json']
    for f,h in load('confirm/manifest.json')['source'].items():
        assert digest(here/f)==h
    assert load('select/lock.json')['locked_utc']<load('confirm/selection_hash.json')['before_test']
    data=load('confirm/summary.json')
    assert data['choices']==load('select/lock.json')['choices']
    with (E/'comparison.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==44
    for row in rows:
        key='/'.join(row[k] for k in ('snapshot','support','family'))
        assert data['means'][key][row['mode_schedule']]['s100']==float(row['NMSE'])
    success=0
    rng=np.random.default_rng(1217301)
    idx=np.hstack([rng.integers(k,k+128,(4000,128)) for k in [0,128]])
    with np.load(E/'confirm/paired.npz') as z:
        for key,choice in sorted(data['choices'].items()):
            if '/128/' not in key:continue
            for control,schedule in [('same','mu'),('best',choice['combined'])]:
                row=data['contrasts'][key][control]['s100']
                delta=z[key+'/reset-'+schedule+'/full-mu/s100']
                ci=np.quantile(delta[idx].mean(axis=1),[.025/8,1-.025/8])
                assert abs(delta.mean()-row['mean'])<1e-12
                assert np.max(np.abs(ci-row['family']))<1e-12
                success+=int(ci[0]>0)
    assert success==data['primary_positive']
    assert load('readout/summary.json')['main']==hashes['confirm/summary.json']
    for seed in ['101301','101302']:
        with np.load(E/f'precision/deltas_{seed}.npz') as v:
            assert abs(v['fp32'].mean()-load('precision/audit.json')['summary'][seed]['delta32'])<1e-12
    print(f'PASS {len(hashes)} hashes, {len(rows)} result rows, {success}/8 primary contrasts positive')
if __name__=='__main__':main()
