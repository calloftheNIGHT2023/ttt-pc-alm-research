from pathlib import Path
import sys,os
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'uwb_budget'))
os.environ['BUDGET_DIR']=str(here.parents[1]/'results'/'uwb_budget_20261221')
from common import *
import native
from collections import defaultdict
H=here
B=R
R=Path(os.environ.get('FRONTIER_DIR',H.parents[1]/'results'/'uwb_frontier_20261221'))
NEW={'SC':'Compact','SN':'NoProj','SF':'Free','SG':'GN'}
TYPES={**{n:n for n in BASE+EXTRA},**NEW,'C0':'Compact'}
SINGLE=['Closed','Multi']
def steps(n):return [1] if n in SINGLE else list(range(1,9))
def keys():return [(s,n,k) for s in SEEDS for n in TYPES for k in steps(n)]
def key(s,n,k):return f'{s}_{n}_{k}'
FAMS={'Compact':['Compact','SC','C0'],'Free':['Free','SF'],'GN':['GN','SG','Robust'],'LM':['LM'],'PC':['PC','Vector'],'Global':['Global','Weighted'],'Local':['Local'],'Closed':['Closed','Multi'],'NoProj':['NoProj','SN'],'Flex':['Flex']}
PRIMARY=['Compact','Free','GN','LM']
BUDGET=[.25,.5,.75,1.,1.5,2.,3.,4.]
TARGET=[35,32,30,29,28,27,26,25]
NAMES=ROUTES[:6]
def prior():
    freeze()
    locked=get(H.parent/'uwb_budget'/'evidence'/'chain.json')
    for n in ['train','pre','support','scores']:assert verify(B/n)==locked[n]
    return {n:locked[n] for n in ['train','pre','support','scores']}
def code():
    files='THEORY.md PROTOCOL.md front.py kernel.cpp engine.py pre.py fit.py timeit_front.py score.py spectral.py'.split()
    return {k:sha(H/k) for k in files}|{'old':sha(H.parent/'uwb_budget'/'native.cpp')}
def guard():
    verify(R/'pre')
    rec=get(R/'pre'/'freeze.json')
    assert rec['source']==code() and rec['prior']==prior() and rec['lib']==sha(R/'build'/'simd.dll')
def getmodel(n,s,init=False):
    if n in NEW:
        m=Compact(NEW[n]) if n in ('SC','SN') else Solver(NEW[n])
        if not init:m.load_state_dict(torch.load(R/'train'/f'{s}_{n}.pt',weights_only=True,map_location='cpu'))
        if init:
            with torch.no_grad():m.ctrl[:,1].zero_()
        return m.eval()
    if n=='C0':
        m=model('Compact',s)
        with torch.no_grad():
            m.ctrl[1:,0]+=m.ctrl[1:,1]*math.log(.01)
            m.ctrl[:,1].zero_()
        return m
    return model(n,s)
def temp(m,k):
    return float(np.exp(np.interp(k,K,m.temps.detach().numpy()).clip(-8,2)))
def forward(m,args):
    # Independent PyTorch evaluation of every integer prefix, retaining original log temperatures.
    A,y,Q=args
    if isinstance(m,Compact):
        traj=m(*args,trace=True)
    elif m.name in ['Closed','Multi']:
        return m(*args)[0][:1]
    elif m.name in CORE:
        traj=m(*args,trace=True)[2]
    else:
        w=start(A,y)[0];traj=[];prev=0.
        for j,(b,v,t,c,d,mom,r) in enumerate(m.ctrl):
            lam=(b+v*prev).clamp(-9,3).exp()
            diff=w[:,:,None]-A[:,None];u=unit(diff);res=y[:,None,:,None]-norm(diff)
            wt=(1+(res/r.clamp(-5,2).exp())**2).reciprocal() if m.name=='Robust' else 1.
            mat=u.mT@(u*wt)+lam[...,None]*torch.eye(3,dtype=w.dtype)
            step=torch.linalg.solve(mat,u.mT@(res*wt)).squeeze(-1)
            w=w+(1 if m.name=='LM' else 1.3*t.sigmoid())*step
            prev=(res.square().mean(2)+.01).log()
            traj.append(w)
    return torch.stack([read(w,A,y,Q,temp(m,i+1))[0] for i,w in enumerate(traj)])
def raw2(n,columns):
    p=csvpath(n)
    with p.open() as f:head=f.readline().strip().split(',')
    a=np.loadtxt(p,skiprows=1,delimiter=',',usecols=[head.index(k) for k in ('from_id '+columns).split()])
    return a[a[:,0]==2,1:]
def stations():
    V=np.zeros((3,13,3));b=np.zeros((3,13))
    for s in [1,2]:
        t=raw2(CA[s],'to_id range tag_pos_x tag_pos_y tag_pos_z gt_range')
        for i in np.unique(t[:,0]).astype(int):
            a=t[t[:,0]==i];x=a[:,2:5];r=a[:,5]
            V[s,i]=np.linalg.lstsq(np.c_[-2*x,np.ones(len(x))],r*r-(x*x).sum(1),rcond=None)[0][:3]
            assert np.max(abs(np.linalg.norm(x-V[s,i],axis=1)-r))<1e-8
            b[s,i]=np.median(a[:,1]-r)
    return V,b
def geometry(A,Q):
    x=A.mean(1,keepdims=True)
    def gram(z):
        a=z-x;u=a/np.linalg.norm(a,axis=2,keepdims=True)
        return u.transpose(0,2,1)@u/z.shape[1]
    sv,v=np.linalg.eigh(gram(A));h=(v.transpose(0,2,1)@gram(Q)@v).diagonal(axis1=1,axis2=2)
    return sv,h
def layouts():
    A=original()['ids']
    ids=A[np.unique(A[:,:5],axis=0,return_index=True)[1]]
    v,_=stations()
    X=v[1,ids]
    s,h=geometry(X[:,:5],X[:,5:])
    return ids,X,s,h,h[:,0]/s[:,0]
def groupid(ids):
    a,x,s,h,L=layouts()
    find={tuple(v):int(l>np.median(L)) for v,l in zip(a,L)}
    return np.array([find[tuple(i)] for i in ids])
def devices():
    V,b=stations();sets=[]
    for j,n in enumerate(NAMES):
        s=int(n[-1])
        a=raw2(n,'time_s to_id range')
        assert np.all(np.diff(a[:,0])>=0)
        idx=np.searchsorted(a[:,0],np.arange(0,a[-1,0]-.1,.1))
        z=idx[idx+7<len(a),None]+np.arange(8)
        mask=(np.ptp(a[z,0],axis=1)<.06)&(np.sort(a[z,1],axis=1)==[4,5,6,7,9,10,11,12]).all(1)
        keep=[]
        for r in z[mask]:
            if not keep or r[0]>keep[-1][-1]:keep.append(r)
        z=np.stack(keep)
        ids=a[z,1].astype(int)
        sets.append(dict(A=V[s,ids[:,:5]],Y=np.maximum(.05,a[z[:,:5],2]-b[s,ids[:,:5]]),Q=V[s,ids[:,5:]],
                         route=np.full(len(z),j),time=a[z,0],row=z,ids=ids))
    out={k:np.concatenate([q[k] for q in sets]) for k in sets[0]}
    out['group']=groupid(out['ids'])
    return out
def devset():
    a=dict(np.load(B/'support'/'support.npz'));idx=a['route']<6
    a={k:v[idx] for k,v in a.items()}
    y=np.concatenate([raw(n,'gt_range')[a['row'][a['route']==j,5:],0] for j,n in enumerate(NAMES)])
    return a,y
def ref(a):
    verify(R/'pred')
    return np.concatenate([raw2(n,'gt_range')[a['row'][a['route']==j,5:],0] for j,n in enumerate(NAMES)])
