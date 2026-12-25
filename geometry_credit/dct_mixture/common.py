import sys,os
from pathlib import Path
DIR=Path(__file__).resolve().parent
OLD=DIR.parent/'dct_sign'
sys.path.insert(0,str(OLD))
from blocks import *
PRE=DIR.parents[1]/'results'/'dct_sign_20261218'
OUT=Path(os.environ.get('MIX_ROOT',DIR.parents[1]/'results'/'dct_mixture_20261218'))
TRAIN=['Shared','Full','Reset','Dynamic','DynamicMean']
CLOSED=['Closed','MultiClosed']
BASE=['OldFull','OldReset','OldDynamic']
ALL=TRAIN+CLOSED+BASE
STEPS=[1,4,10,25,50,100]
def modes(arm):return ['flat'] if arm in CLOSED else ['flat','pulse']
def names(arm):
    for seed in SEEDS:
        for init in modes(arm):yield seed,init,f'{arm}_{seed}_{init}'
def source():
    return {k:sha(DIR/k) for k in ['THEORY.md','PROTOCOL.md','common.py','model.py','prepare.py','fit.py']}|{'../dct_sign/'+k:sha(OLD/k) for k in ['solver_dct.py','blocks.py','audit_dct.py']}
def verify_code():
    assert get(OUT/'freeze'/'plan.json')['files']==source()
    return verify(OUT/'freeze')
def check_prior():
    a=get(PRE/'lock'/'selection.json')
    for k,h in a['sha'].items():assert sha(OLD/k)==h
    datahash=verify(PRE/'data')
    pairs={}
    for arm in ['Full','Reset','Dynamic']+CLOSED:
        assert verify(PRE/arm)==a['parents'][arm]
        assert get(PRE/arm/'freeze.json')['data']==datahash
        hist=[json.loads(z) for z in (PRE/arm/'steps.jsonl').read_bytes().splitlines()]
        assert len(hist)==len(modes(arm))*192
        for z in hist:assert pairs.setdefault((z['seed'],z['j']),z['hash'])==z['hash']
    for seed in SEEDS:
        with np.load(PRE/'data'/f'{seed}.npz') as a:
            x=dict(a)
            for i in range(96):
                assert pairs[seed,i+1]==hashlib.sha256(b''.join(x[k][32*i:32*i+32].tobytes() for k in sorted(x))).hexdigest()
    return datahash
def ck(arm,seed,init):
    p=OUT/arm if arm in TRAIN else PRE/arm.removeprefix('Old')
    f=p/f'{seed}_{init}_096.pt'
    assert sha(f)==get(p/'manifest.json')['sha'][f.name]
    return f
def forks(arm):
    if arm=='Full':return ['Shared','Reset']
    if arm=='Shared':return ['Full','Reset']
    return []
