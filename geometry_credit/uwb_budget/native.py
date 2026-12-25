from common import *
import subprocess,ctypes
from functools import lru_cache
def build():
    d=R/'build';d.mkdir(exist_ok=True)
    gcc=Path('C:/msys64/mingw64/bin/g++.exe')
    env=os.environ.copy()
    env['PATH']=str(gcc.parent)+os.pathsep+env['PATH']
    flags=['-std=c++17','-shared','-static','-O3','-march=native','-fno-math-errno','-ffp-contract=off']
    dll=d/'native.dll'
    if dll.exists():raise FileExistsError(dll)
    subprocess.run([str(gcc),*flags,str(H/'native.cpp'),'-o',str(dll)],env=env,check=True)
    return dict(compiler=subprocess.check_output([str(gcc),'--version'],env=env,text=True).splitlines()[0],flags=flags)
@lru_cache
def library():
    dll=ctypes.CDLL(str(R/'build'/'native.dll'))
    dll.invoke.restype=ctypes.c_double
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    dll.invoke.argtypes=[ctypes.c_int,ptr,ctypes.c_int,ptr,ctypes.c_int,ptr]
    return dll
def packed(a):
    n=len(a['A'])
    z=np.ascontiguousarray(np.column_stack([a[k].reshape(n,-1) for k in ['A','Y','Q']]),dtype='d')
    assert z.shape==(n,29)
    return z
def params(m,name):
    raw=m.state_dict()
    tab=raw['ctrl'].numpy().copy() if 'ctrl' in raw else np.zeros((8,7))
    sig=lambda z:1/(1+np.exp(-z))
    tab[:,2:5]=sig(tab[:,2:5])
    tab[:,5]=sig(tab[:,5]) if name=='Flex' else .95*np.tanh(tab[:,5])
    if name=='Weighted':tab[:,6]=sig(tab[:,6])
    elif name=='LM':tab[:,6]=np.exp(tab[:,0])
    else:tab[:,6]=np.exp(tab[:,6].clip(-5,2))
    temp=np.exp(raw['temps'].numpy().clip(-8,2))
    lam=float(torch.exp(raw['lam'].clamp(-10,5))) if 'lam' in raw else 1.
    return np.ascontiguousarray(np.r_[tab.ravel(),temp,lam])
def call(name,z,param,j,out):
    assert z.shape==(len(z),29) and param.shape==(61,) and out.shape==(len(z),3) and 0<=j<4
    return library().invoke(METHODS.index(name),z,len(z),param,j,out)
def predict_native(name,z,par):
    pred=np.empty((4,len(z),3))
    for j in range(4):call(name,z,par,j,pred[j])
    assert np.isfinite(pred).all()
    return pred
