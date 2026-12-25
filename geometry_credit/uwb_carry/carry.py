from pathlib import Path
import os,sys,functools,ctypes,subprocess,time
H=Path(__file__).resolve().parent
S=H.parent/'uwb_select'
sys.path.insert(0,str(S))
import select_core as old
from select_core import o,e,torch,np,seal,sha,get,write,verify,now,inputs,output,forward,native,tab,key,start,read,audit
from solver import unit,norm
R=Path(os.environ.get('CARRY_DIR',H.parents[1]/'results'/'uwb_carry_20261221'))
TRAIN=['apriltag_s3','zigzag_s3','loop-2d-fast_s3']
DEV=['loop-2d-fast_s1','loop-2d-fast_s2','eight_s2','loop-3d-z_s3']
TEST=['eight_s3','ell_s3','loop-2d_s3','zigzag_s2','loop-3d_s1','loop-3d_s2','loop-3d_s3','loop-2d_s4']
assert sorted(list(o.CAL.values())+TRAIN+DEV+TEST)==sorted(o.PATHS)
SEEDS=[1222511,1222512]
BUD=[.75,1.,1.5,2.,4.]
NEW=['Carry','Reset','Self','Fixed','Pool']
FAMS={n:[n] for n in NEW+old.NEW}|{'Free':['Free','SF'],'GN':['GN','SG','Robust'],
    'LM':['LM','SL'],'Vector':['Vector','SV'],'Compact':['Compact','SC'],'Closed':['Closed'],'Multi':['Multi']}
ARMS=sum(FAMS.values(),[])
def base(n):return 'LM' if n=='SL' else o.base(n)
def steps(n):return e.steps(base(n))
def keys():return [(s,n,k) for s in SEEDS for n in ARMS for k in steps(n)]
def prior():
    assert old.guard()==get(S/'evidence/chain.json')['freeze']
    assert verify(old.R/'build')==get(S/'evidence/chain.json')['build']
    return [old.guard(),verify(old.R/'build'),sha(S/'select_core.py')]
def source():
    return {n:sha(H/n) for n in ['THEORY.md','PROTOCOL.md','carry.cpp','carry.py','train.py','bench.py']}
def guard():
    h=verify(R/'freeze')
    x=get(R/'freeze/record.json')
    assert x['source']==source() and x['prior']==prior() and x['data']==o.pathhash()
    return h
def build():
    gcc=Path('C:/msys64/mingw64/bin/g++.exe')
    env=os.environ.copy();env['PATH']=str(gcc.parent)+os.pathsep+env['PATH']
    d=R/'build';d.mkdir()
    flags=get(e.R/'build/build.json')['flags']
    subprocess.run([str(gcc),*flags,'-I',str(e.F if hasattr(e,'F') else o.F),'-I',str(e.R/'build'),str(H/'carry.cpp'),'-o',str(d/'carry.dll')],check=True,env=env)
    write(d/'build.json',dict(flags=flags,compiler=subprocess.check_output([str(gcc),'--version'],text=True,env=env).splitlines()[0]))
    seal(d)
@functools.lru_cache
def func():
    lib=ctypes.CDLL(str(R/'build/carry.dll'))
    fn=lib.choose_gate
    q=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,q,ctypes.c_int,q,ctypes.c_int,q];fn.restype=ctypes.c_double
    return fn
class Carry(o.Solver):
    def __init__(self,n):
        super().__init__('Free')
        self.arm=n
        self.coeff=torch.nn.Parameter(torch.zeros((8,4),dtype=torch.float64))
    def forward(self,A,Y,Q,allsteps=False,cut='original',trace=False):
        p=start(A,Y)[0];w=p;d=torch.zeros_like(p)
        h=torch.zeros_like(w[:,:,None,:]).expand(-1,-1,5,-1)
        m=torch.zeros_like(h[...,:1]);scores=[];diag=[]
        for k,params in enumerate(self.ctrl):
            lam=params[0].clamp(-9,3).exp()
            beta,a,b=params[2:5].sigmoid();nu=.95*params[5].tanh()
            v=(w+nu*d)[:,:,None]-h-A[:,None]
            u=unit(v);r=Y[:,None,:,None]-norm(v)
            z=r-(u*h).sum(-1,keepdim=True)
            if k==0:first=u
            if self.arm=='Reset' or cut=='reset' or (cut=='last' and k==7):m=torch.zeros_like(m)
            if cut=='rotate':m=m.roll(1,dims=2)
            if self.arm=='Self':m=.5*(m+r)
            elif self.arm=='Pool':
                inn=z-m;m=m+inn-inn.mean(2,keepdim=True)
            else:
                U=first if self.arm=='Fixed' or cut=='fixed' else u
                G=U.mT@U+.0001*torch.eye(3,dtype=u.dtype)
                def project(t):return t-U@torch.linalg.solve(G,U.mT@t)
                m=m+project(z-m)
                if trace:
                    cur=project(z)
                    diag.append(torch.cat([m-cur,cur],-1).square().mean((1,2)))
            t=self.coeff[k];r2=r*r
            f=t[0]*r2+(.2*t[1])*r
            if cut!='off':f=f+t[2]*r*m+(.2*t[3])*m
            gate=(1.+f/(.04+r2)).clamp(0,2)
            X=u*r
            nxt=(w+beta*(gate*X).mean(2)+lam*p)/(1+lam)
            d=nxt-w;w=nxt
            h=-a*d[:,:,None]+(b*beta)*X
            if allsteps or k+1 in e.K:
                temp=e.temp(self,k+1) if allsteps else self.temps[e.K.index(k+1)].clamp(-8,2).exp()
                scores.append(read(w,A,Y,Q,temp)[0])
        return (torch.stack(scores),torch.stack(diag)) if trace else torch.stack(scores)
def init(n):
    if n in NEW:return Carry(n)
    if n in old.NEW:return old.Gate(n)
    return o.init(base(n))
def net(s,n):
    m=init(n)
    m.load_state_dict(torch.load(R/'train'/f'{s}_{n}.pt',map_location='cpu',weights_only=True))
    return m.eval()
def apply(m,n,args):
    return m(*args) if n in NEW+old.NEW else output(m,args)
def param(m,n):
    if n in NEW:return np.ascontiguousarray(np.r_[e.par(m,'Free'),m.coeff.detach().numpy().ravel()])
    return old.param(m,base(n))
def call(z,pars,n,k,mode,out):
    if n in NEW:
        assert pars.shape==(105,) and z.shape==(len(z),29) and 1<=k<=8 and out.shape==(len(z),3) and mode==1
        return func()(NEW.index(n),z,len(z),pars,k,out)
    return old.call(z,pars,base(n),k,mode,out)
def simulate(z,pars,n,k,mode):
    a=np.empty((len(z),3))
    call(z,pars,n,k,mode,a);assert np.isfinite(a).all()
    return a
@torch.no_grad()
def match(m,n,a):
    if n not in NEW:return old.match(m,base(n),a)
    p=m(*inputs(a),allsteps=True).numpy()
    q=m(*inputs(a)).numpy()
    z=native.packed(a);params=param(m,n)
    got=np.stack([simulate(z,params,n,k,1) for k in steps(n)])
    gaps=[float(abs(p[[0,1,3,7]]-q).max()),float(abs(p-got).max())]
    assert max(gaps)<1e-8,(n,gaps)
    return gaps+[0.]
def labels(names,a):
    if names==TEST:verify(R/'pred')
    else:assert names in [TRAIN,DEV]
    return np.concatenate([o.data(n,'gt_range')[a['row'][a['route']==j,5:],0] for j,n in enumerate(names)])
