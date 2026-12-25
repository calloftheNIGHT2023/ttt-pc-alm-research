from pathlib import Path
import sys,os
DIR=Path(__file__).resolve().parent
MIX=DIR.parent/'dct_mixture'
sys.path.insert(0,str(MIX))
from common import check_prior,OLD,PRE,OUT as LAST
from blocks import *
OUT=Path(os.environ.get('JOINT_DIR',DIR.parents[1]/'results'/'dct_joint_20261218'))
ITER=['Joint','DynJoint','Dynamic','Full','Diag','Reset']
ALL=ITER+['Closed','MultiClosed','Posterior']
SWAPS=['Full','Diag','Reset']
def names(a):
    for seed in SEEDS:
        for init in (['flat','pulse'] if a in ITER else ['flat']):
            yield seed,init,f'{a}_{seed}_{init}'
def sources():
    files=['THEORY.md','PROTOCOL.md','settings.py','net.py','train.py','checks.py','../dct_mixture/common.py','../dct_mixture/model.py','../dct_sign/blocks.py','../dct_sign/solver_dct.py','../dct_sign/audit_dct.py']
    return {k:sha(DIR/k) for k in files}
def verify_plan():
    assert get(OUT/'pre'/'freeze.json')['sha']==sources()
    return verify(OUT/'pre')
def digest(x,sl):return hashlib.sha256(b''.join(x[k][sl].tobytes() for k in sorted(x))).hexdigest()
def modelname(a,key):return OUT/a/(key+'.pt')
