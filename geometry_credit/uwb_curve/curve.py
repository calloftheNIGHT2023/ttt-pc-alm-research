from pathlib import Path
import os,sys,functools,ctypes,subprocess,time
H=Path(__file__).resolve().parent
C=H.parent/'uwb_carry'
sys.path.insert(0,str(C))
import lm_repair
import carry as prev
from carry import o,e,torch,np,seal,sha,get,write,verify,now,inputs,output,forward,native,tab,key,start,read,unit,norm,base,steps,old
import audit_curve as audit
R=Path(os.environ.get('CURVE_DIR',H.parents[1]/'results'/'uwb_curve_20261221_r1'))
CAL={1:'loop-3d_s1',2:'loop-3d_s2',3:'grid_s3',4:'zigzag_s4'}
TRAIN=['apriltag_s3','zigzag_s3','loop-2d-fast_s3']
DEV=['eight_s3','loop-2d_s3','loop-3d-z_s3','loop-3d_s3']
TEST=['loop-2d_s1','loop-2d-fast_s1','loop-2d_s2','loop-2d-fast_s2','eight_s2','zigzag_s2','ell_s3','loop-2d_s4']
assert sorted(list(CAL.values())+TRAIN+DEV+TEST)==sorted(o.PATHS)
SEEDS=[1222611,1222612]
BUD=[.75,1.,1.5,2.,4.]
NEW=['Curve','CReset','CSelf','CSnap','CRaw']
CUSTOM=NEW+prev.NEW+old.NEW
FAMS={n:[n] for n in NEW+['Carry','Reset','Self','Fixed','Now','Solo','Select','Tie']}|{n:prev.FAMS[n] for n in ['Free','GN','LM','Vector','Compact','Closed','Multi']}
ARMS=sum(FAMS.values(),[])
def keys():return [(s,n,k) for s in SEEDS for n in ARMS for k in steps(n)]
def prior():
    rec=get(C/'evidence/chain.json')['stages']
    assert prev.guard()==rec['freeze']
    assert verify(prev.R/'build')==rec['build'] and verify(prev.R/'scalar')==rec['scalar']
    return {n:rec[n] for n in ['freeze','build','scalar']}|{'repair':sha(C/'lm_repair.py')}
def source():
    return {n:sha(H/n) for n in ['THEORY.md','PROTOCOL.md','curve.cpp','curve.py','train.py','measure.py','audit_curve.py']}
def data(n,keys):
    p=o.PATHS[n]
    with p.open() as f:cols=f.readline().strip().split(',')
    d=np.loadtxt(p,skiprows=1,delimiter=',',usecols=[cols.index(k) for k in ('from_id '+keys).split()])
    return d[d[:,0]==(2 if n[-1] in '12' else 1),1:]
def calibrate():
    V=np.zeros((5,13,3));B=np.zeros((5,13))
    for j,n in CAL.items():
        t=data(n,'to_id range tag_pos_x tag_pos_y tag_pos_z gt_range')
        for i in np.unique(t[:,0]).astype(int):
            z=t[t[:,0]==i];X=z[:,2:5];y=z[:,5]
            M=np.c_[-2*X,np.ones(len(X))]
            v,_,rank,_=np.linalg.lstsq(M,y*y-(X*X).sum(1),rcond=None)
            assert rank==4 and abs(np.linalg.norm(X-v[:3],axis=1)-y).max()<1e-7
            V[j,i]=v[:3];B[j,i]=np.median(z[:,1]-y)
    return V,B
def contexts(names,V,b):
    arr=[]
    for j,n in enumerate(names):
        s=int(n[-1]);t=data(n,'time_s to_id range')
        assert np.all(np.diff(t[:,0])>=0.)
        first=np.searchsorted(t[:,0],np.arange(0,t[-1,0]-.1,.1))
        i=first[first+7<len(t),None]+np.arange(8)
        valid=(np.ptp(t[i,0],axis=1)<.06)&(np.sort(t[i,1],axis=1)==[4,5,6,7,9,10,11,12]).all(1)
        keep=[]
        for r in i[valid]:
            if not keep or r[0]>keep[-1][-1]:keep.append(r)
        ii=np.stack(keep);ids=t[ii,1].astype(int)
        assert np.unique(ii).size==ii.size
        arr.append(dict(A=V[s,ids[:,:5]],Q=V[s,ids[:,5:]],Y=np.maximum(.05,t[ii[:,:5],2]-b[s,ids[:,:5]]),
                row=ii,route=np.full(len(ii),j),ids=ids,time=t[ii,0]))
    return {k:np.concatenate([q[k] for q in arr]) for k in arr[0]}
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
    subprocess.run([str(gcc),*flags,'-I',str(e.F if hasattr(e,'F') else o.F),'-I',str(e.R/'build'),str(H/'curve.cpp'),'-o',str(d/'curve.dll')],check=True,env=env)
    write(d/'build.json',dict(flags=flags,compiler=subprocess.check_output([str(gcc),'--version'],text=True,env=env).splitlines()[0]))
    seal(d)
@functools.lru_cache
def func():
    lib=ctypes.CDLL(str(R/'build/curve.dll'))
    fn=lib.choose_gate
    q=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,q,ctypes.c_int,q,ctypes.c_int,q];fn.restype=ctypes.c_double
    return fn
class Curve(o.Solver):
    def __init__(self,n):
        super().__init__('Free')
        self.arm=n
        self.coeff=torch.nn.Parameter(torch.zeros((8,6),dtype=torch.float64))
    def forward(self,A,Y,Q,allsteps=False,cut='original',trace=False):
        p=start(A,Y)[0];w=p;d=torch.zeros_like(p)
        h=torch.zeros_like(w[:,:,None,:]).expand(-1,-1,5,-1)
        m=torch.zeros_like(h[...,:1]);scores=[];diag=[]
        for k,params in enumerate(self.ctrl):
            lam=params[0].clamp(-9,3).exp()
            beta,a,b0=params[2:5].sigmoid();nu=.95*params[5].tanh()
            v=(w+nu*d)[:,:,None]-h-A[:,None]
            u=unit(v);r=Y[:,None,:,None]-norm(v)
            z=r-(u*h).sum(-1,keepdim=True)
            G=u.mT@u+.0001*torch.eye(3,dtype=u.dtype)
            reset=self.arm=='CReset' or cut in ('clear','both') or (cut=='last' and k==7)
            if cut=='rotate':m=m.roll(1,dims=2)
            delta=torch.linalg.solve(G,u.mT@z)
            hz=u@delta
            b=norm((w+nu*d)[:,:,None]-A[:,None]+delta.mT)-norm(v)-(u*(delta.mT+h)).sum(-1,keepdim=True)
            if self.arm=='CRaw' or cut in ('raw','both'):b=torch.zeros_like(b)
            hb=u@torch.linalg.solve(G,u.mT@b)
            cur=z-b-hz+hb
            if reset:l=torch.zeros_like(m)
            elif self.arm=='CSelf':l=m
            elif self.arm=='CSnap':l=hz
            else:l=u@torch.linalg.solve(G,u.mT@m)
            m=.5*(m+r) if self.arm=='CSelf' else cur+l
            if trace:diag.append(torch.cat([l,cur],-1).square().mean((1,2)))
            t=self.coeff[k];r2=r*r;inv=1./(.04+r2)
            f=t[0]*r2+(.2*t[1])*r+t[2]*r*cur+(.2*t[3])*cur
            gate=(1.+f*inv).clamp(0,2)
            step=gate*r+(t[4]+(.2*t[5])*r*inv)*(hb+l)
            X=u*r
            nxt=(w+beta*(u*step).mean(2)+lam*p)/(1+lam)
            d=nxt-w;w=nxt
            h=-a*d[:,:,None]+(b0*beta)*X
            if allsteps or k+1 in e.K:
                temp=e.temp(self,k+1) if allsteps else self.temps[e.K.index(k+1)].clamp(-8,2).exp()
                scores.append(read(w,A,Y,Q,temp)[0])
        return (torch.stack(scores),torch.stack(diag)) if trace else torch.stack(scores)
def init(n):return Curve(n) if n in NEW else prev.init(n)
def net(s,n):
    m=init(n)
    m.load_state_dict(torch.load(R/'train'/f'{s}_{n}.pt',map_location='cpu',weights_only=True))
    return m.eval()
def apply(m,n,args):
    return m(*args) if n in CUSTOM else output(m,args)
def param(m,n):
    if n in NEW:return np.ascontiguousarray(np.r_[e.par(m,'Free'),m.coeff.detach().numpy().ravel()])
    return prev.param(m,n)
def call(z,pars,n,k,mode,out):
    if n in NEW:
        assert pars.shape==(121,) and z.shape==(len(z),29) and 1<=k<=8 and out.shape==(len(z),3) and mode==1
        return func()(NEW.index(n),z,len(z),pars,k,out)
    return prev.call(z,pars,n,k,mode,out)
def simulate(z,pars,n,k,mode):
    a=np.empty((len(z),3))
    call(z,pars,n,k,mode,a);assert np.isfinite(a).all()
    return a
@torch.no_grad()
def match(m,n,a):
    if n not in NEW:return prev.match(m,n,a)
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
    return np.concatenate([data(n,'gt_range')[a['row'][a['route']==j,5:],0] for j,n in enumerate(names)])
