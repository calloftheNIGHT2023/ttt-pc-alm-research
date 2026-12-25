from pathlib import Path
import os,sys,functools,ctypes,subprocess,csv
H=Path(__file__).resolve().parent
U=H.parent/'uwb_orders'
os.environ['ORDERS_DIR']=str(H.parents[1]/'results'/'uwb_orders_20261221')
sys.path.insert(0,str(U))
import core_order as o
from core_order import e,torch,np,seal,sha,get,write,verify,now,inputs,output,forward,native,tab,key,SEEDS,BUD,steps,base
from solver import start,radial,read
import audit_rows as audit
R=Path(os.environ.get('SELECT_DIR',H.parents[1]/'results'/'uwb_select_20261221_r1'))
TEST=['loop-2d-fast_s2','zigzag_s2','loop-2d-fast_s3','loop-3d-z_s3']
assert set(TEST).isdisjoint(o.PATHS)
for n in TEST:
    files=list((o.ROOT/'results').glob('uwb_*_*/source/'+n+'.csv'))
    assert len(files)==1
    o.PATHS[n]=files[0]
NEW=['Select','Tie','Solo','Corr','Now']
FAMS={n:[n] for n in NEW}|o.FAMS
ARMS=sum(FAMS.values(),[])
def keys():return [(s,n,k) for s in SEEDS for n in ARMS for k in steps(n)]
def prior():
    rec=get(U/'evidence/chain.json')['stages']
    for n in ['freeze','pre','train']:assert verify(o.R/n)==rec[n]
    plan=get(o.R/'freeze/plan.json')
    assert o.source()==plan['source']
    assert all(sha(o.PATHS[n])==h for n,h in plan['data'].items())
    return {n:rec[n] for n in ['freeze','pre','train']}
def source():
    return {n:sha(H/n) for n in ['THEORY.md','PROTOCOL.md','select.cpp','select_core.py','train_select.py']}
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
    subprocess.run([str(gcc),*flags,'-I',str(e.F if hasattr(e,'F') else o.F),'-I',str(e.R/'build'),str(H/'select.cpp'),'-o',str(d/'select.dll')],check=True,env=env)
    write(d/'build.json',dict(flags=flags,compiler=subprocess.check_output([str(gcc),'--version'],text=True,env=env).splitlines()[0]))
    seal(d)
@functools.lru_cache
def func():
    lib=ctypes.CDLL(str(R/'build/select.dll'))
    fn=lib.choose_gate
    q=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,q,ctypes.c_int,q,ctypes.c_int,q];fn.restype=ctypes.c_double
    return fn
class Gate(o.Solver):
    def __init__(self,n):
        super().__init__('Vector' if n=='Tie' else 'Free')
        self.arm=n
        self.coeff=torch.nn.Parameter(torch.zeros((8,3),dtype=torch.float64))
    def forward(self,A,Y,Q,allsteps=False,intervene='original',trace=False):
        p=start(A,Y)[0];w=p;d=torch.zeros_like(w);h=0.;scores=[];traces=[]
        for k,params in enumerate(self.ctrl):
            lam=params[0].clamp(-9,3).exp()
            beta=params[2].sigmoid();a=params[3].sigmoid()
            b=a if self.arm=='Tie' else params[4].sigmoid()
            nu=0. if self.arm=='Tie' else .95*params[5].tanh()
            X,r=radial((w+nu*d)[:,:,None]-h,A,Y)
            r2=r*r
            c=(X*(X.sum(2,keepdim=True)-X)).sum(-1,keepdim=True)*.25
            t=self.coeff[k]
            u=(t[0]*c if self.arm!='Solo' else 0.)+((t[1]*r2+t[2]*.2*r) if self.arm!='Corr' else 0.)
            diff=u/(.04+r2)
            now=self.arm=='Now'
            avg=(X*(1.+diff).clamp(0,2)).mean(2) if now else X.mean(2)
            nxt=(w+beta*avg+lam*p)/(1+lam)
            d=nxt-w;w=nxt
            if k<7:
                g=b.expand_as(diff) if now else (b+diff).clamp(0,1)
                if trace:traces.append(torch.cat([g,torch.ones_like(g)*b,c,r],-1))
                if intervene=='off' or (k==6 and intervene=='last_off'):g=b
                elif intervene=='mean' or (k==6 and intervene=='last_mean'):g=g.mean(2,keepdim=True)
                elif intervene=='rotate':g=g.roll(1,dims=2)
                elif k==6 and intervene.startswith('restore'):
                    g=g.clone();g[:,:,int(intervene[-1])]=b
                h=-a*d[:,:,None]+beta*g*X
            if allsteps or (k+1 in e.K):
                temp=e.temp(self,k+1) if allsteps else self.temps[e.K.index(k+1)].clamp(-8,2).exp()
                scores.append(read(w,A,Y,Q,temp)[0])
        return (torch.stack(scores),torch.stack(traces)) if trace else torch.stack(scores)
def net(s,n):
    if n not in NEW:return o.model(s,n)
    m=Gate(n)
    m.load_state_dict(torch.load(R/'train'/f'{s}_{n}.pt',map_location='cpu',weights_only=True))
    assert m.ctrl[:,1].abs().max()==0
    return m.eval()
def param(m,n):
    if n in NEW:return np.ascontiguousarray(np.r_[e.par(m,m.name),m.coeff.detach().numpy().ravel()])
    return e.par(m,base(n))
def call(z,pars,n,k,mode,out):
    if n in NEW:
        assert pars.shape==(97,) and z.shape==(len(z),29) and 1<=k<=8 and out.shape==(len(z),3) and mode==1
        return func()(NEW.index(n),z,len(z),pars,k,out)
    return e.call(z,pars,base(n),k,mode,out)
def simulate(z,pars,n,k,mode):
    a=np.empty((len(z),3))
    call(z,pars,n,k,mode,a);assert np.isfinite(a).all()
    return a
@torch.no_grad()
def match(m,n,a):
    if n not in NEW:return e.match(m,base(n),a)
    p=m(*inputs(a),allsteps=True).numpy()
    q=m(*inputs(a)).numpy()
    z=native.packed(a);params=param(m,n)
    got=np.stack([simulate(z,params,n,k,1) for k in steps(n)])
    gaps=[float(abs(p[[0,1,3,7]]-q).max()),float(abs(p-got).max())]
    assert max(gaps)<1e-8,(n,gaps)
    return gaps+[0.]
def labels(a):
    verify(R/'pred')
    return np.concatenate([o.data(n,'gt_range')[a['row'][a['route']==j,5:],0] for j,n in enumerate(TEST)])
