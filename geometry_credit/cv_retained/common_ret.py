import sys,os,time,hashlib,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RETAINED_ROOT',HERE.parents[1]/'results'/'cv_retained_20261218'))
sys.path.insert(0,str(HERE.parent/'cv_direction'))
from data import torch,np,old,features,streams,verify,seal,now,get,write,sha,task,spec,loss,acc,Signed,BACK
from retained import *
SEEDS=[1218501,1218502]
def code():
    names=['PROTOCOL.md','THEORY.md','retained.py','fit_ret.py','common_ret.py','queue_ret.py','../cv_direction/data.py','../cv_direction/signed_model.py','../cv_pretrained/base.py','../cv_matched/kernel.py']
    return {k:sha(HERE/k) for k in names}
def initset(arm):return ['flat','pulse'] if arm in DYN else ['flat']
def ck(pt):
    m=Head().double()
    m.load_state_dict(torch.load(pt,weights_only=True,map_location='cpu'))
    return m.eval()
def batch(F,g,training=False):
    t=task(F,g)
    dig=hashlib.sha256()
    for a in t:dig.update(a.numpy().tobytes())
    return spec(F,'raw',t,training),dig.hexdigest()
def active(arm):
    return dict(Full=316,Reset=316,Observer=319,Direct=311,Linear=308,Closed=3,ClosedRead=14,Weighted=17,Kernel=5)[arm]
