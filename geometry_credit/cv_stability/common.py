import sys,math,time,json,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cv_e2e'))
from train import old,torch,np,sha,now,get,write,files,inputs,Solver,S,loss,unpack,check
from evaluate import verify
BASE=HERE.parents[1]/'results'/'cv_e2e_20261218'
def prior(C):
    tr=BASE/'training'
    verify(tr)
    assert get(tr/'freeze.json')['sha']==inputs(C)
    return tr
def training(C):
    P=old.paths(C)
    return old.checked(P,'basis')['basis'],old.checked(P,'train')[:40000]
def seal(d):
    write(d/'manifest.json',dict(utc=now(),sha=files(d)))
    verify(d)
def checkpoint(path):
    m=Solver().double()
    m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return m
def vec(m):
    return torch.cat([p.grad.flatten() for p in m.parameters()])
