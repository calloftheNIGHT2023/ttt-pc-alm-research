from pathlib import Path
import sys,os
H=Path(__file__).resolve().parent
U=H.parent/'uwb_branch'
sys.path.insert(0,str(U))
os.environ['UWB_DIR']=str(H.parents[1]/'results'/'uwb_branch_20261219')
from solver import *
H=Path(__file__).resolve().parent
OLD=R
R=Path(os.environ.get('BUDGET_DIR',H.parents[1]/'results'/'uwb_budget_20261221'))
EXTRA=['Compact','NoProj','Flex']
BASE=['PC','Vector','Free','Global','Weighted','Local','Closed','Multi','GN','Robust','LM']
METHODS=BASE+EXTRA+['Transfer','Drop']
CA={1:'loop-3d_s1',2:'loop-3d_s2',3:'loop-3d_s3',4:'loop-2d_s4'}
ROUTES=['loop-2d_s1','loop-2d-fast_s1','loop-2d_s2','loop-2d-fast_s2','eight_s2','zigzag_s2','grid_s3','zigzag_s4']
def csvpath(n):return (OLD if n==CA[3] else R)/'source'/(n+'.csv')
def raw(n,cols):
    p=csvpath(n)
    names=p.open().readline().strip().split(',')
    a=np.loadtxt(p,skiprows=1,delimiter=',',usecols=[names.index(c) for c in ('from_id '+cols).split()])
    return a[a[:,0]==1,1:]
def oldcheck():
    ref=get(U/'evidence'/'chain.json')
    for k in ['input','pre','train']:assert verify(OLD/k)==ref[k]
    assert get(OLD/'pre'/'freeze.json')['source']==src()
    return {k:ref[k] for k in ['input','pre','train']}
def code():
    names=['THEORY.md','PROTOCOL.md','common.py','native.cpp','native.py','pre.py','train.py','bench.py','predict.py','score.py']
    return {n:sha(H/n) for n in names}
def freeze():
    verify(R/'pre')
    f=get(R/'pre'/'freeze.json')
    assert f['source']==code() and f['old']==oldcheck()
    assert f['data']=={n:sha(csvpath(n)) for n in list(CA.values())+ROUTES}
    assert f['dll']==sha(R/'build'/'native.dll')
def original():return dict(np.load(OLD/'input'/'train.npz'))
def calibrate():
    V=np.zeros((5,13,3));B=np.zeros((5,13))
    for j,n in CA.items():
        r=raw(n,'to_id range tag_pos_x tag_pos_y tag_pos_z gt_range')
        for i in np.unique(r[:,0]).astype(int):
            a=r[r[:,0]==i];x=a[:,2:5];d=a[:,5]
            V[j,i]=np.linalg.lstsq(np.c_[-2*x,np.ones(len(x))],d*d-(x*x).sum(1),rcond=None)[0][:3]
            assert abs(np.linalg.norm(x-V[j,i],axis=1)-d).max()<1e-8
            B[j,i]=np.median(a[:,1]-d)
    old=np.load(OLD/'input'/'stations.npz')
    assert np.array_equal(old['V'],V[3]) and np.array_equal(old['b'],B[3])
    return V,B
def contexts():
    V,B=calibrate()
    arr=[]
    for j,name in enumerate(ROUTES):
        s=int(name[-1])
        a=raw(name,'time_s to_id range')
        assert np.all(np.diff(a[:,0])>=0.)
        first=np.searchsorted(a[:,0],np.arange(0,a[-1,0]-.1,.1))
        idx=first[first+7<len(a),None]+np.arange(8)
        ok=(np.ptp(a[idx,0],axis=1)<.06)&np.all(np.sort(a[idx,1],axis=1)==[4,5,6,7,9,10,11,12],axis=1)
        sel=[]
        for r in idx[ok]:
            if not sel or sel[-1][-1]<r[0]:sel.append(r)
        ix=np.stack(sel)
        ids=a[ix,1].astype(int)
        assert len(np.unique(ix))==ix.size
        arr.append(dict(A=V[s,ids[:,:5]],Y=np.maximum(.05,a[ix[:,:5],2]-B[s,ids[:,:5]]),
             Q=V[s,ids[:,5:]],time=a[ix,0],row=ix,route=np.full(len(ix),j),ids=ids))
    out={k:np.concatenate([q[k] for q in arr]) for k in arr[0]}
    assert all(np.isfinite(a).all() for a in out.values())
    return out
def labels(a):
    verify(R/'pred')
    return np.concatenate([raw(n,'gt_range')[a['row'][a['route']==j,5:],0] for j,n in enumerate(ROUTES)])
class Compact(Solver):
    def __init__(self,name):
        super().__init__('PC')
        self.name=name
        with torch.no_grad():self.ctrl[:,5].copy_(self.ctrl[:,3])
    def forward(self,A,y,Q,Kmax=8,trace=False,init=None):
        w0=start(A,y)[0] if init is None else init
        w=w0;out=[];states=[];prev=0.
        for i in range(Kmax):
            b,v,t,c,g,f,_=self.ctrl[i]
            lam=(b+v*prev).clamp(-9,3).exp()
            z=w[:,:,None]-A[:,None];length=norm(z)
            u=torch.where(length>1e-10,z/length.clamp_min(1e-10),z.new_tensor([1.,0.,0.]))
            r=y[:,None,:,None]-length
            mean=(r*u).mean(2)
            if i:
                mean=mean+alpha*d+anchor*last*(w-w0)
                if self.name not in ('NoProj','Drop'):
                    mean=mean-project*(u*(u*d[:,:,None]).sum(-1,keepdim=True)).mean(2)
            new=(w+t.sigmoid()*mean+lam*w0)/(1+lam)
            d=new-w;w=new
            last=lam;prev=(r.square().mean(2)+.01).log()
            alpha=c.sigmoid()
            project=g.sigmoid() if self.name=='Flex' else alpha
            anchor=f.sigmoid() if self.name=='Flex' else alpha
            if trace:states.append(w)
            if i+1 in K:
                out.append(read(w,A,y,Q,self.temps[K.index(i+1)].clamp(-8,2).exp())[0])
        return torch.stack(states) if trace else torch.stack(out)
def model(name,seed):
    if name in BASE:return trained(name,seed)
    m=Compact(name)
    if name in EXTRA:
        m.load_state_dict(torch.load(R/'train'/f'{name}_{seed}.pt',map_location='cpu',weights_only=True))
    else:m.load_state_dict(trained('PC',seed).state_dict())
    return m.eval()
def output(m,args):
    pred=m(*args)
    return pred if isinstance(m,Compact) else pred[0]
