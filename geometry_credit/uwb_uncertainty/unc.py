from pathlib import Path
import os,sys,functools,ctypes,subprocess,time
H=Path(__file__).resolve().parent
V=H.parent/'uwb_curve'
sys.path.insert(0,str(V))
import curve as prev
from curve import o,e,torch,np,seal,sha,get,write,verify,now,inputs,output,forward,native,tab,key,start,read,unit,norm,base,steps,old
from audit_rows import rebuild
R=Path(os.environ.get('UNC_DIR',H.parents[1]/'results'/'uwb_uncertainty_20261222'))
CAL={1:'loop-2d_s1',2:'loop-2d_s2',3:'grid_s3',4:'loop-2d_s4'}
TRAIN=['eight_s2','ell_s3','zigzag_s2']
DEV=['loop-2d-fast_s1','loop-2d-fast_s2','loop-3d_s2','zigzag_s4']
TEST=['apriltag_s3','zigzag_s3','loop-2d-fast_s3','eight_s3','loop-2d_s3','loop-3d-z_s3','loop-3d_s3','loop-3d_s1']
assert sorted(list(CAL.values())+TRAIN+DEV+TEST)==sorted(o.PATHS)
assert not set(TEST)&set(prev.TEST)
SEEDS=[1222711,1222712]
BUD=[.75,1.,1.5,2.,4.]
NEW=['U','Fresh','Station','Flat','Write','Keep','Linear']
CUSTOM=NEW+prev.CUSTOM
FAMS={n:[n] for n in NEW+['Curve','CReset','CSelf','Reset','Self','Carry','Now']}|{n:prev.FAMS[n] for n in ['Free','GN','LM','Closed','Multi']}
ARMS=sum(FAMS.values(),[])
def keys():return [(s,n,k) for s in SEEDS for n in ARMS for k in steps(n)]
def prior():
    rec=get(V/'evidence/chain.json')['stages']
    assert prev.guard()==rec['freeze'] and verify(prev.R/'build')==rec['build']
    return [rec['freeze'],rec['build'],sha(o.H/'audit_rows.py')]
def source():
    return {n:sha(H/n) for n in ['THEORY.md','PROTOCOL.md','unc.cpp','unc.py','train.py','timing.py']}
def data(n,keys):
    p=o.PATHS[n]
    with p.open() as f:cols=f.readline().strip().split(',')
    d=np.loadtxt(p,skiprows=1,delimiter=',',usecols=[cols.index(k) for k in ('from_id '+keys).split()])
    return d[d[:,0]==1,1:]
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
    subprocess.run([str(gcc),*flags,'-I',str(e.F if hasattr(e,'F') else o.F),'-I',str(e.R/'build'),str(H/'unc.cpp'),'-o',str(d/'unc.dll')],check=True,env=env)
    write(d/'build.json',dict(flags=flags,compiler=subprocess.check_output([str(gcc),'--version'],text=True,env=env).splitlines()[0]))
    seal(d)
@functools.lru_cache
def func():
    lib=ctypes.CDLL(str(R/'build/unc.dll'))
    fn=lib.choose_gate
    q=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,q,ctypes.c_int,q,ctypes.c_int,q];fn.restype=ctypes.c_double
    return fn
class Unc(o.Solver):
    def __init__(self,n):
        super().__init__('Free')
        self.arm=n
        self.coeff=torch.nn.Parameter(torch.zeros((8,8),dtype=torch.float64))
    def forward(self,A,Y,Q,allsteps=False,cut='original',trace=False):
        p=start(A,Y)[0];w=p;d=torch.zeros_like(p)
        h=torch.zeros_like(w[:,:,None,:]).expand(-1,-1,5,-1)
        m=torch.zeros_like(h[...,:1]);local=m;scores=[];diag=[]
        for k,params in enumerate(self.ctrl):
            lam=params[0].clamp(-9,3).exp()
            beta,a,b0=params[2:5].sigmoid();nu=.95*params[5].tanh()
            v=(w+nu*d)[:,:,None]-h-A[:,None]
            u=unit(v);r=Y[:,None,:,None]-norm(v)
            z=r-(u*h).sum(-1,keepdim=True)
            G=u.mT@u+.04*torch.eye(3,dtype=u.dtype)
            inverse=torch.linalg.inv(G)
            pilot=inverse@(u.mT@z)
            vhat=(w+nu*d)[:,:,None]-A[:,None]+pilot.mT
            length=norm(vhat)
            post=Y[:,None,:,None]-length
            R2=(.01+post.square().mean(2,keepdim=True))*inverse.diagonal(dim1=-2,dim2=-1).sum(-1)[:,:,None,None]
            risk=torch.minimum(2*R2.sqrt(),norm(unit(vhat)-u)*R2.sqrt()+.5*R2/length.clamp_min(1.e-10))
            g=.04/(.04+risk.square())
            if self.arm=='Flat' or cut in ('flat','flatclear'):g=torch.ones_like(g)
            pre=z-u@pilot
            val=pre if self.arm=='Linear' else post
            wr=.5*(1. if self.arm=='Keep' or cut=='noWrite' else g)*val
            left=(1.-.5*(1. if self.arm=='Write' or cut=='noKeep' else g))*m
            if self.arm=='Fresh':left=pre-post
            if self.arm=='Station':left=m
            if cut in ('clear','flatclear') or (cut=='last' and k==7):left=torch.zeros_like(left)
            if cut=='off':left=torch.zeros_like(left);wr=torch.zeros_like(wr)
            local=.5*(local+r)
            m=.8*m+.2*r if self.arm=='Station' else left+wr
            if trace:diag.append(torch.cat([left,wr],-1).square().mean((1,2)))
            t=self.coeff[k]
            f=(t[0]*r+.2*t[1])*r+(t[2]*r+.2*t[3])*local+(t[4]*r+.2*t[5])*wr+(t[6]*r+.2*t[7])*left
            gate=(1.+f/(.04+r*r)).clamp(0,2)
            X=u*r
            nxt=(w+beta*(gate*X).mean(2)+lam*p)/(1+lam)
            d=nxt-w;w=nxt
            h=-a*d[:,:,None]+(b0*beta)*X
            if allsteps or k+1 in e.K:
                temp=e.temp(self,k+1) if allsteps else self.temps[e.K.index(k+1)].clamp(-8,2).exp()
                scores.append(read(w,A,Y,Q,temp)[0])
        return (torch.stack(scores),torch.stack(diag)) if trace else torch.stack(scores)
def init(n):return Unc(n) if n in NEW else prev.init(n)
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
        assert pars.shape==(137,) and z.shape==(len(z),29) and 1<=k<=8 and out.shape==(len(z),3) and mode==1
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
