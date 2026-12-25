from pathlib import Path
import os,sys
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/'dct_sign'))
from blocks import *
from scipy.special import expit
R=Path(os.environ.get('GRID_DIR',DIR.parents[1]/'results'/'grid_budget_20261219'))
TR=[1219001,1219002]
N=12;J=.35;C=8;K=[1,2,4,8,16]
ARMS=['PC','Dynamic','Reset','Closed','MultiClosed']
TASKS=['P','I']
def jobs(arm):
    for task in TASKS:
        for seed in TR:yield task,seed,f'{task}_{arm}_{seed}'
def frozen():
    files=['THEORY.md','PROTOCOL.md','grid.py','solver.py','check.py','train.py','../dct_sign/blocks.py']
    return {k:sha(DIR/k) for k in files}
def setup():
    assert get(R/'pre'/'plan.json')['sha']==frozen()
    return verify(R/'pre')
def samples(table,ids,g):
    from PIL import Image
    n=len(ids);rc=g.integers(0,21,(n,2))
    luminance=[]
    for (r,c),i in zip(rc,ids):
        rgb=np.asarray(Image.open(io.BytesIO(table['img'][int(i)].as_py()['bytes'])).convert('RGB'))
        luminance.append(rgb[r:r+12,c:c+12]@np.array([.299,.587,.114]))
    truth=(np.array(luminance)>=128).astype('float64')
    y=2*truth-1+g.standard_normal(truth.shape)
    w=g.choice([-1.,1.],(n,C,N,N))
    return dict(y=y,w=w,ids=ids,rc=rc),truth
def source_table(split):
    import pyarrow as pa
    p=CACHE/('cifar10-'+split+'.arrow')
    assert sha(p)==HASH[split]
    return pa.ipc.open_stream(pa.memory_map(str(p))).read_all()
def exact(y,coupling=J):
    """Row forward/backward, vertical transfer by Kronecker products."""
    n,h,w=y.shape;b=1<<w
    S=2*((np.arange(b)[:,None]>>np.arange(w))&1).astype('float64')-1
    field=y@S.T+coupling*(S[:,1:]*S[:,:-1]).sum(1)
    phi=np.exp(field-field.max(2,keepdims=True))
    mix=np.exp(-2*coupling)
    def move(v):
        for i in range(w):
            u=v.reshape(n,-1,2,1<<i)
            v=(u+mix*u[:,:,::-1,:]).reshape(n,b)
        return v/v.sum(1,keepdims=True)
    l=np.ones((n,b));left=[l]
    for i in range(1,h):
        l=move(l*phi[:,i-1]);left.append(l)
    out=np.empty_like(y);right=np.ones((n,b))
    for i in reversed(range(h)):
        p=left[i]*phi[:,i]*right
        out[:,i]=(p/p.sum(1,keepdims=True))@(S>0)
        if i:right=move(right*phi[:,i])
    return out
def oracle(y):
    return np.concatenate([exact(y[i:i+8]) for i in range(0,len(y),8)])
def messages(y,coupling=J):
    """Synchronous sum-product in half log odds."""
    incoming=np.zeros((4,*y.shape))
    vals=[]
    for j in range(1,max(K)+1):
        h=y+incoming.sum(0)
        z=np.arctanh(np.tanh(coupling)*np.tanh(h[None]-incoming))
        incoming[0,:,1:,:]=z[1,:,:-1,:]
        incoming[1,:,:-1,:]=z[0,:,1:,:]
        incoming[2,:,:,1:]=z[3,:,:,:-1]
        incoming[3,:,:,:-1]=z[2,:,:,1:]
        if j in K:vals.append(expit(2*(y+incoming.sum(0))))
    return np.stack(vals)
def digest(x,i):
    return hashlib.sha256(b''.join(x[k][i].tobytes() for k in sorted(x))).hexdigest()
def data():
    assert setup()
    d=R/'data';d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),pre=setup(),source=HASH['train']))
    t=source_table('train')
    for s in TR:
        g=np.random.default_rng(s);ids=g.permutation(40000)[:1024]
        x,truth=samples(t,ids,g)
        start=time.perf_counter()
        p=oracle(x['y'])
        print(s,p.shape,'seconds',time.perf_counter()-start,flush=True)
        np.savez(d/f'{s}.npz',**x,I=truth,P=p)
    seal(d)
if __name__=='__main__':data()
