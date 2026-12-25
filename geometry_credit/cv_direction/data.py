import sys,os,time,math,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('SIGNED_ROOT',HERE.parents[1]/'results'/'cv_direction_20261218'))
BACK=HERE.parents[1]/'results'/'cv_pretrained_20261218_fp32'
os.environ['PC_VISION_ROOT']=str(BACK)
sys.path.insert(0,str(HERE.parent/'cv_pretrained'))
import base as legacy
from base import torch,np,old,features,batch,streams,verify,seal,now,get,write,sha,vec
# cv_e2e/solver.py is already imported by the old implementation.
from signed_model import Signed
SEEDS=[1218401,1218402]
GEOS=['raw','white']
ARMS=['Full','Reset','Zero','Direct']
def frozen():
    return {k:sha(HERE/k) for k in ['THEORY.md','PROTOCOL.md','data.py','signed_model.py','fit.py','example.py',
        '../cv_pretrained/base.py','../cv_matched/kernel.py']}
def task(F,g):
    i,w,y,Y,_,_=batch(F,g,True)
    return i,w,2*y-1,2*Y-1
def spec(F,geo,t,fp=False):
    i,w,y,Y=t
    x=F[geo][i]
    x=x-x[:,:128].mean(1,keepdim=True)
    sp=old.k.spectral(x[:,:128],x[:,128:],w)[:4]
    if fp:return tuple(v.float() for v in sp),y.float(),Y.float()
    return sp,y,Y
def loss(P,Y):return torch.nn.functional.softplus(-P*Y).mean()
def acc(P,Y):return ((P>=0)==(Y>0)).double().mean(1)
def ck(path):
    m=Signed().double()
    m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return m.eval()
