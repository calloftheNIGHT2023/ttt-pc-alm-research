"""Only fixed image transforms. The decoder receives B, d, slopes, m and starts."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import time,hashlib,json,sys,io
from datetime import datetime,timezone
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DCT_ROOT',HERE.parents[1]/'results'/'dct_sign_20261218'))
CACHE=Path.home()/'Documents/ChatGPT/TTT&PCALM/cdp_review/dataset_cache/uoft-cs___cifar10/plain_text/0.0.0/0b2714987fa478483af9968de7c934580d0bb9a2'
HASH={'train':'29b574d534d6625c23a36e17d801eca805850044e15f127ab0a4074b78fe0f48','test':'b37399b84e3f70eda10813a7ec6f5a4a6be2d0b686fe4549936c0d5cbd33a158'}
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=1,allow_nan=False)
def files(d):return {p.name:sha(p) for p in d.iterdir() if p.is_file() and p.name!='manifest.json'}
def verify(d):
    assert get(d/'manifest.json')['sha']==files(d),d
    return sha(d/'manifest.json')
def seal(d):
    write(d/'manifest.json',dict(utc=now(),sha=files(d)))
    verify(d)
SEEDS=[1218701,1218702]
ARMS=['Full','Reset','Dynamic','MeanField','Closed','MultiClosed','Enum']
def inits(arm):return ['flat','pulse'] if arm in ARMS[:4] else ['flat']
def source():return {k:sha(HERE/k) for k in ['THEORY.md','PROTOCOL.md','blocks.py','solver_dct.py','fit_dct.py','preflight.py']}
def geometry():
    x=np.arange(8)
    U=np.cos(np.pi*(x[:,None]+.5)*x/8)/2
    U[:,0]/=np.sqrt(2.)
    ij=[(u,s-u) for s in [1,2,3] for u in range(s+1)]
    columns=np.stack([np.outer(U[:,i],U[:,j]) for i,j in ij])
    return U,np.c_[columns[:,0,:],columns[:,:,0]].T,tuple(np.array(k) for k in zip(*ij))
def decode(a,idx):
    U,B,ij=geometry()
    c=a.copy()
    coeff=c[np.arange(len(a)),idx[:,0],idx[:,1]].copy()
    target=coeff[:,ij[0],ij[1]].copy()
    coeff[:,ij[0],ij[1]]=0.
    def block(d,e):return U@c[np.arange(len(c)),idx[:,0]+d,idx[:,1]+e]@U.T
    left=block(0,-1)
    top=block(-1,0)
    known=U@coeff@U.T
    d=np.c_[top[:,-1,:]-known[:,0,:],left[:,:,-1]-known[:,:,0]]
    grad=np.c_[top[:,-1,:]-top[:,-2,:],left[:,:,-1]-left[:,:,-2]]
    scale=np.maximum(1,np.sqrt((target**2).mean(1)))[:,None]
    return dict(d=d/scale,grad=grad/scale,m=abs(target)/scale,scale=scale),target
def data(split,table,ids,seed):
    from PIL import Image
    g=np.random.default_rng(seed)
    idx=g.integers(1,4,(len(ids),2))
    U,B,ij=geometry()
    data=[];targets=[]
    for i in range(0,len(ids),128):
        imgs=np.array([np.asarray(Image.open(io.BytesIO(table['img'][int(j)].as_py()['bytes'])).convert('RGB')) for j in ids[i:i+128]])
        x=imgs@np.array([.299,.587,.114])
        blocks=x.reshape(-1,4,8,4,8).transpose(0,1,3,2,4)
        coeff=np.rint((U.T@blocks@U)/8)
        inputs,target=decode(coeff,idx[i:i+128])
        if i==0 and split!='test':
            np.testing.assert_allclose(U@(U.T@blocks@U)@U.T,blocks,atol=1e-9)
            for j,(a,b) in enumerate(idx[:len(coeff)]):coeff[j,a,b,ij[0],ij[1]]*=-1
            neg,tx=decode(coeff,idx[:len(coeff)])
            for k in inputs:np.testing.assert_array_equal(inputs[k],neg[k])
            assert np.array_equal(-tx,target)
        data.append(inputs);targets.append(target)
    A={k:np.concatenate([v[k] for v in data]) for k in data[0]}
    # Same starts for all methods. They depend on magnitudes only.
    A.update(ids=ids,block=idx,W=A['m'][:,:,None]*g.choice([-1.,1.],(len(ids),9,32)))
    return A,np.concatenate(targets)
def build(test=False):
    import pyarrow as pa
    name='test' if test else 'train'
    if test:
        verify(ROOT/'lock')
        assert get(ROOT/'lock'/'selection.json')['src']==source()
    d=ROOT/('queries' if test else 'data')
    d.mkdir(parents=True,exist_ok=False)
    arrow=CACHE/('cifar10-'+name+'.arrow')
    assert sha(arrow)==HASH[name]
    write(d/'freeze.json',dict(utc=now(),src=source(),data=HASH[name],lock=sha(ROOT/'lock'/'selection.json') if test else None))
    t=pa.ipc.open_stream(pa.memory_map(str(arrow))).read_all()
    if test:
        ix=np.random.default_rng(1218721).permutation(len(t))[:2048].reshape(2,-1)
        arr=[data(name,t,x,1218721+j) for j,x in enumerate(ix)]
        np.savez(d/'input.npz',**{k:np.concatenate([v[k] for v,_ in arr]) for k in arr[0][0]})
        np.save(d/'answers.npy',np.concatenate([y for _,y in arr]))
    else:
        for seed in SEEDS+[1218711]:
            n=768 if seed==1218711 else 3072
            ids=np.random.default_rng(seed).permutation(10000 if n==768 else 40000)[:n]+(40000 if n==768 else 0)
            inp,y=data(name,t,ids,seed)
            np.savez(d/f'{seed}.npz',**inp,Y=y)
    seal(d)
    print('sealed',name,flush=True)
if __name__=='__main__':build(sys.argv[1]=='test')
