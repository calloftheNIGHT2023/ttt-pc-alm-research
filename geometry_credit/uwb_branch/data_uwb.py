from pathlib import Path
import sys,os
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'dct_sign'))
from blocks import np,time,now,sha,get,write,seal,verify,hashlib
R=Path(os.environ.get('UWB_DIR',H.parents[1]/'results'/'uwb_branch_20261219'))
CAL='loop-3d'
TRAIN=['eight','ell','loop-2d']
TEST=['apriltag','loop-2d-fast','loop-3d-z','zigzag']
SEEDS=[1219601,1219602];K=[1,2,4,8]
CORE=['PC','Local','Global','Weighted','Vector','Free']
LEARN=CORE+['Closed','Multi','Mirror','GN','Robust']
ARMS=LEARN+['LM','Cut','Zero','Copy']
def file(name):return R/'source'/(name+'_s3.csv')
def src():
    names='THEORY.md PROTOCOL.md fetch.ps1 data_uwb.py solver.py pre.py fit.py predict.py measure.py score.py'.split()
    return {p.name:sha(p) for p in [H/n for n in names]+[H.parent/'dct_sign'/'blocks.py']}
def load(name,cols):
    p=file(name)
    with p.open() as f:names=f.readline().strip().split(',')
    return np.loadtxt(p,skiprows=1,delimiter=',',usecols=[names.index(k) for k in cols.split()])
def calib():
    a=load(CAL,'to_id range tag_pos_x tag_pos_y tag_pos_z gt_range')
    V=np.zeros((13,3));bias=np.zeros(13)
    for i in np.unique(a[:,0]).astype(int):
        t=a[a[:,0]==i]
        x=t[:,2:5];d=t[:,5]
        V[i]=np.linalg.lstsq(np.c_[-2*x,np.ones(len(x))],d*d-(x*x).sum(1),rcond=None)[0][:3]
        assert np.max(abs(np.linalg.norm(x-V[i],axis=1)-d))<1e-8
        bias[i]=np.median(t[:,1]-d)
    return V,bias
def windows(name):
    d=load(name,'time_s to_id')
    assert np.all(np.diff(d[:,0])>=0)
    j=np.searchsorted(d[:,0],np.arange(0,d[-1,0]-.1,.1))
    idx=j[j+7<len(d),None]+np.arange(8)
    mask=(d[idx[:,-1],0]-d[idx[:,0],0]<.06)&(np.sort(d[idx,1],axis=1)==np.array([4,5,6,7,9,10,11,12])).all(1)
    idx=idx[mask]
    keep=[]
    for s in idx:
        if not keep or s[0]>keep[-1][-1]:keep.append(s)
    idx=np.stack(keep)
    assert len(np.unique(idx))==idx.size
    return idx,d[idx,1].astype(int),d[idx,0]
def batch(names,V,bias,train):
    seq=[]
    for code,name in enumerate(names):
        idx,ids,t=windows(name)
        read=load(name,'range') # Only these first five range readings get into the solver.
        y=np.maximum(.05,read[idx[:,:5]]-bias[ids[:,:5]])
        a=dict(A=V[ids[:,:5]],Y=y,Q=V[ids[:,5:]],time=t,ids=ids,rows=idx,code=np.full(len(idx),code))
        if train:a['label']=load(name,'gt_range')[idx[:,5:]]
        assert all(np.isfinite(v).all() for v in a.values())
        seq.append(a)
    return {k:np.concatenate([s[k] for s in seq]) for k in seq[0]}
def prepare():
    d=R/'input';d.mkdir(exist_ok=True)
    assert not list(d.iterdir())
    V,b=calib()
    train=batch(TRAIN,V,b,True)
    np.savez(d/'train.npz',**train)
    np.savez(d/'stations.npz',V=V,b=b)
    for s in SEEDS:
        rng=np.random.default_rng(s)
        np.save(d/f'{s}.npy',np.array([rng.choice(len(train['Y']),32,replace=False) for _ in range(160)]))
    write(d/'archive.json',{n:sha(file(n)) for n in [CAL]+TRAIN+TEST})
    seal(d)
def lock():
    verify(R/'input');verify(R/'pre')
    f=get(R/'pre'/'freeze.json')
    assert f['source']==src() and f['data']==verify(R/'input')
    assert get(R/'input'/'archive.json')=={n:sha(file(n)) for n in [CAL]+TRAIN+TEST}
def testing():
    lock();verify(R/'train')
    d=R/'contexts';d.mkdir()
    with np.load(R/'input'/'stations.npz') as z:a=batch(TEST,z['V'],z['b'],False)
    assert 'label' not in a
    np.savez(d/'support.npz',**a)
    write(d/'start.json',dict(utc=now(),train=verify(R/'train')))
    seal(d)
    return a
def truth(a):
    verify(R/'pred')
    points=[];ref=[]
    for i,n in enumerate(TEST):
        rows=a['rows'][a['code']==i]
        raw=load(n,'tag_pos_x tag_pos_y tag_pos_z gt_range')
        points.append(raw[rows[:,4],:3]);ref.append(raw[rows[:,5:],3])
    return np.concatenate(points),np.concatenate(ref)
