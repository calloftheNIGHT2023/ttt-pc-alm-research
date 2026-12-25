import sys,os,time,hashlib,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cv_stability'))
from common import old,torch,np,Solver,loss,now,write,sha,get,seal,verify,checkpoint,vec
from anchored import anchored
from gate import unroll
ROOT=HERE.parents[1]/'results'/'cv_pretrained_20261218'
if os.environ.get('PC_VISION_ROOT'):ROOT=Path(os.environ['PC_VISION_ROOT'])
SEEDS=[1218301,1218302]
GEOS=['raw','white']
ARMS=['Full','Reset','Ridge']
CK=Path.home()/'Documents/Codex/2026-11-18/wan/work/torch_hub/checkpoints/resnet50-0676ba61.pth'
DATA=Path.home()/'Documents/ChatGPT/TTT&PCALM/cdp_review/dataset_cache/uoft-cs___cifar10/plain_text/0.0.0/0b2714987fa478483af9968de7c934580d0bb9a2'
HASH={'weight':'0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a',
      'train':'29b574d534d6625c23a36e17d801eca805850044e15f127ab0a4074b78fe0f48',
      'test':'b37399b84e3f70eda10813a7ec6f5a4a6be2d0b686fe4549936c0d5cbd33a158'}
def code(names):
    return {n:sha(HERE/n) for n in names}
def source():
    h=code(['PROTOCOL.md','THEORY.md','base.py','features.py','../cv_stability/anchored.py','../cv_stability/gate.py',
            '../cv_stability/common.py','../cv_e2e/solver.py','../cv_e2e/train.py','../cv_matched/kernel.py'])
    assert h['../cv_stability/anchored.py']=='99b68482ebd57ee2fa0be2535f6afe999c3a90a0e12c7e5acfe8781f63c7eb16'
    assert h['../cv_stability/gate.py']=='d51c276adf232447306472242a71457ab51cb07fb9ebe57b4dd1ac67911d9ea8'
    return h
def features(split):
    d=ROOT/('test_features' if split=='test' else 'features')
    verify(d)
    assert get(d/'freeze.json')['code']==source()
    f=torch.load(d/'projected.pt',map_location='cpu',weights_only=True)
    span={'train':slice(0,40000),'valid':slice(40000,None),'test':slice(None)}[split]
    return {key:(v[span] if key!='scale' else v) for key,v in f.items()}
def streams(seed):
    return tuple(torch.Generator().manual_seed(seed*100+i) for i in range(5))
def batch(F,gen,semantic=False):
    ids=torch.stack([torch.randperm(len(F['raw']),generator=gen[0])[:192] for j in range(8)])
    b=torch.randn(8,64,1,dtype=torch.double,generator=gen[1])/8
    group=torch.stack([torch.randperm(10,generator=gen[4])<5 for _ in range(8)])
    if semantic:
        labels=F['labels'][ids]
        y=group.gather(1,labels[:,:128]).double()
        target=group.gather(1,labels[:,128:]).double()
    else:
        val=(F['raw'][ids]@b).squeeze(2).abs()
        y=(val[:,:128]+.01*torch.randn(8,128,generator=gen[2],dtype=torch.double)).clamp_min(0)
        target=val[:,128:]
    w=.1*torch.randn(8,64,32,generator=gen[3],dtype=torch.double)/8
    return ids,w,y,target,b,group
def inputs(F,geo,bat,fp=False,match=False):
    ids,w,y,Y=bat[:4]
    keys=F[geo][ids]
    if match and geo=='white':w=w*F['scale'][None,:,None]
    sp=old.k.spectral(keys[:,:128],keys[:,128:],w)[:4]
    if fp:return tuple(v.float() for v in sp),y.float(),Y.float()
    return sp,y,Y
def infer(m,sp,y,arm,trace=False):
    if arm=='Ridge':return unroll(m,sp,y,0,'r2',trace)
    return anchored(m,sp,y,int(arm=='Full'),trace)
