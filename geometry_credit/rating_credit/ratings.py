import sys,os
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'dct_sign'))
from blocks import np,io,time,now,sha,get,write,seal,verify,hashlib
import zipfile
R=Path(os.environ.get('RATING_DIR',H.parents[1]/'results'/'rating_credit_20261219'))
Z=R/'source'/'ml-100k.zip'
S=[1219402,1219403]
K=[1,2,4,8]
CORE=['PC','Local','Dynamic','Hybrid','Reset']
LEARN=CORE+['Closed','MultiClosed','Diagonal','MLP','DenseBP','MF']
ARMS=LEARN+['ALS','Bias','Cut','Recalc']
D=43
def source():
    return {f.name:sha(f) for f in [H/k for k in ['ratings.py','nets.py','fetch.py','pre.py','train.py','predict.py','THEORY.md','PROTOCOL.md']]+[H.parent/'dct_sign'/'blocks.py']}
def data():
    assert Z.stat().st_size==4924029 and sha(Z)=='50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229'
    with zipfile.ZipFile(Z) as z:
        a=np.loadtxt(io.BytesIO(z.read('ml-100k/u.data')),dtype=int)
    r=np.zeros((943,1682))
    r[a[:,0]-1,a[:,1]-1]=a[:,2]
    assert np.count_nonzero(r)==100000 and (r>0).sum(1).min()>=20
    return r
def groups():return np.split(np.random.default_rng(1219400).permutation(943),[400,640])
def als(r):
    mu=r[r>0].mean()
    rng=np.random.default_rng(1219401)
    reg=np.diag([5.]+[10.]*(D-1))
    def step(A,Y):
        out=np.empty((len(A),D))
        for i,row in enumerate(A):
            j=np.flatnonzero(row)
            x=Y[j].copy()
            y=row[j]-mu-x[:,0]
            x[:,0]=1
            out[i]=np.linalg.solve(x.T@x+reg,x.T@y)
        return out
    V=rng.normal(0,.1,(r.shape[1],D))
    V[:,0]=0
    for _ in range(12):
        U=step(r,V)
        V=step(r.T,U)
    b=mu+V[:,0].copy()
    V[:,0]=1
    scale=np.maximum(.01,np.sqrt((U**2).mean(0)))
    return dict(X=V*scale,b=b,scale=scale)
def draws(r,seed,test=False):
    rng=np.random.default_rng(seed)
    def one(ids):
        z=[rng.permutation(np.flatnonzero(r[i])) for i in ids]
        s=np.array([a[:12] for a in z])
        q=[a[12:] if test else a[12:20] for a in z]
        w=rng.choice([-1,1],size=(len(ids),8,D)).astype('f')
        return ids,s,q,w
    if not test:
        for _ in range(160):yield one(rng.choice(groups()[1],24,replace=False))
    else:
        ids=np.repeat(groups()[2],8)
        for i in range(0,len(ids),24):yield one(ids[i:i+24])
def episode(r,rep,ids,s,q,w,train=True):
    X,b=rep['X'],rep['b']
    xs=X[s]
    y=r[ids[:,None],s]-b[s]
    out=dict(x=xs,y=y,w=w,usr=ids,s=s)
    if train:
        q=np.stack(q)
        out.update(z=X[q],base=b[q],label=r[ids[:,None],q],q=q)
    else:
        for i,j in zip(s,q):assert not np.intersect1d(i,j).size
        out.update(q=np.concatenate(q),n=np.array(list(map(len,q))))
    return out
def prepare():
    folder=R/'input'
    folder.mkdir()
    r=data()
    a,b,c=groups()
    assert len(set(a)|set(b)|set(c))==943
    rep=als(r[a])
    np.savez(folder/'fixed.npz',**rep,a=a,b_train=b,c=c)
    for seed in S:
        arr=[episode(r,rep,*d) for d in draws(r,seed)]
        np.savez(folder/f'{seed}.npz',**{k:np.stack([e[k] for e in arr]) for k in arr[0]})
    write(folder/'info.json',dict(utc=now(),archive=sha(Z),ratings=int((r[a]>0).sum()),cold=int((r[a].sum(0)==0).sum()),scale=rep['scale'].tolist()))
    seal(folder)
def frozen():
    verify(R/'input')
    verify(R/'pre')
    assert source()==get(R/'pre'/'freeze.json')['source']
def first():
    with np.load(R/'input'/f'{S[0]}.npz') as z:return {k:z[k][0] for k in z.files}
