from pathlib import Path
import os,sys,csv,json,math,time
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
F=H.parent/'uwb_frontier'
os.environ['FRONTIER_DIR']=str(ROOT/'results'/'uwb_frontier_20261221')
sys.path.insert(0,str(F))
import engine as e
from engine import torch,np,seal,sha,get,write,verify,now,Compact,Solver,inputs,output,forward,native
R=Path(os.environ.get('ORDERS_DIR',ROOT/'results'/'uwb_orders_20261221'))
SEEDS=[1222311,1222312]
CAL={1:'loop-2d_s1',2:'loop-2d_s2',3:'grid_s3',4:'zigzag_s4'}
TRAIN=['eight_s3','ell_s3','loop-2d_s3']
DEV=['loop-2d-fast_s1','eight_s2','apriltag_s3','zigzag_s3']
TEST=['loop-3d_s1','loop-3d_s2','loop-3d_s3','loop-2d_s4']
PATHS={}
for n in list(CAL.values())+TRAIN+DEV+TEST:
    files=list((ROOT/'results').glob('uwb_*_*/source/'+n+'.csv'))
    assert n not in PATHS and len(files)==1,(n,files)
    PATHS[n]=files[0]
FAMS={'C':['Compact','SC','C0'],'Free':['Free','SF','F0'],'V':['Vector','SV'],
      'GN':['GN','SG','Robust'],'LM':['LM'],'Closed':['Closed'],'Multi':['Multi'],
      'NoProj':['NoProj','SN'],'Global':['Global','Weighted'],'Local':['Local'],'Flex':['Flex']}
ALIAS={'SC':'Compact','SV':'Vector','SF':'Free','SG':'GN','SN':'NoProj',
       'C0':'Compact','F0':'Free','VC':'Vector','CV':'Compact'}
FROM={'VC':'SC','CV':'SV','C0':'Compact','F0':'Free'}
STATIC=['SC','SV','SF','SG','SN']
ARMS=sum(FAMS.values(),[])+['VC','CV']
BUD=[.75,1.,1.5,4.]
key=e.key
def base(n):return ALIAS.get(n,n)
def steps(n):return e.steps(base(n))
def models():return [(s,n) for s in SEEDS for n in ARMS]
def keys():return [(s,n,k) for s,n in models() for k in steps(n)]
def pathhash():
    return {n:sha(f) for n,f in PATHS.items()}
def source():
    files=[H/f for f in ['THEORY.md','PROTOCOL.md','pretrain.py','core_order.py','audit_rows.py']]
    files+=[F/'engine.py',F/'front.py',F/'kernel.cpp',H.parent/'uwb_budget'/'common.py',
            H.parent/'uwb_budget'/'native.py',H.parent/'uwb_branch'/'solver.py',
            H.parent/'uwb_branch'/'data_uwb.py',H.parent/'dct_sign'/'blocks.py']
    lib=e.R/'build'
    assert verify(lib)==get(F/'evidence'/'summary.json')['hashes']['build']
    return {str(p.relative_to(H.parent)):sha(p) for p in files}|{'library':sha(lib/'simd.dll')}
def guard():
    h=verify(R/'freeze');pr=get(R/'freeze/plan.json')
    assert pr['source']==source() and pr['data']==pathhash()
    return h
def data(n,keys):
    p=PATHS[n]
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
def labels(names,a):
    if set(names)&set(TEST):
        assert names==TEST
        verify(R/'pred')
    return np.concatenate([data(n,'gt_range')[a['row'][a['route']==j,5:],0] for j,n in enumerate(names)])
def init(n):
    c=base(n)
    return Compact(c) if c in e.EXTRA else Solver(c)
def model(s,n):
    m=init(n)
    if n!='LM':
        m.load_state_dict(torch.load(R/'train'/f'{s}_{FROM.get(n,n)}.pt',map_location='cpu',weights_only=True))
    if n in ['C0','F0']:
        with torch.no_grad():
            m.ctrl[1:,0]+=m.ctrl[1:,1]*math.log(.01)
            m.ctrl[:,1].zero_()
    return m.eval()
def rmse(error,a):
    return 100*np.sqrt(np.mean([error[a['route']==j].mean() for j in np.unique(a['route'])]))
def tab(f,rows):
    with f.open('x',newline='',encoding='utf8') as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
