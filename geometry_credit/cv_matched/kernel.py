"""CPU-only inference kernel. This module has no access to images or query labels."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import math
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_grad_enabled(False)

FIXED=['mu','const0','const0.01','const0.1','const1','const10']
DYNAMIC=[f'{name}_{amp}' for name in ('pulse','early','down','up','period','rss','tozero') for amp in ('0.1','1','10')]
MENU=FIXED+DYNAMIC
STEPS=(2,10,30,100)

def parameters(d):
    return {k:float(d['log_'+k].double().exp()) for k in ('mu_pc','g','c','sr','prox')}|dict(cal=d['cal'].double().tolist())

def spectral(K,Q,W):
    L,V=torch.linalg.eigh(K.mT @ K)
    assert L.min()>0
    return (K@V,Q@V,V.mT@W,L[:,:,None],V)

def terms(kind,name,j):
    typ,a=(name.split('_') if '_' in name else ('fixed',0))
    if typ=='fixed':
        return float(name=='mu'),0. if name=='mu' else float(name[5:]),0.
    freq={'pulse':float(j==0),'early':float(j<10),'period':float(j%10==0),
          'up':j/99,'down':1-j/99,'tozero':float(j==0),'rss':0.}
    return float(typ!='tozero'),float(a)*freq[typ],float(a)*(typ=='rss')

def read(z,r,n):
    if n==192:
        return z.gather(2,r.argmin(-1,keepdim=True).expand(-1,z.shape[1],-1)).squeeze(-1)
    wt=torch.softmax((-n/32)*(r/r.amin(-1,keepdim=True).clamp_min(1e-12)-1),-1)
    return (z*wt).sum(-1)

def run(spec,y,c,kind,mode,name,steps=100):
    # Shape (batch, dimension, starts). All methods within each family execute
    # identical dense kernels, including the statistic used by the RSS schedule.
    K,Q,w,L,V=spec
    n=K.shape[1]
    scale=L.mean(1,keepdim=True)
    mu=c['mu_pc']
    p=scale*(c['prox'] if kind=='soft' else 0.)
    y=y[:,:,None]
    power=y.square().mean(1,keepdim=True).clamp_min(1e-16)
    h=torch.zeros((K.shape[0],n,w.shape[-1]),dtype=K.dtype)
    keep=float(mode=='full')
    apply=float(mode!='off')
    out={}
    for j in range(steps):
        z=K@w
        r=(z.abs()-y).square().mean(1,keepdim=True)
        b0,b1,b2=terms(kind,name,j)
        beta=mu*b0+scale*(b1+b2*(r/power).clamp(0,1))
        old=h*keep
        a=z-old
        if kind=='hard':
            t=torch.where(a>=0,y,-y)
            h=(old+t-z)*.5
            target=t
        else:
            pos=((2*y+a)/3).clamp_min(0)
            neg=((-2*y+a)/3).clamp_max(0)
            delta=(neg.abs()-y).square()-(pos-y).square()+.5*((neg-a).square()-(pos-a).square())
            prob=torch.sigmoid(delta/(c['c']*r+1e-6))
            act=prob*pos+(1-prob)*neg
            h=(old+act-z)/(1+c['g']*r)
            target=act+apply*h
        rhs=K.mT@target+p*w
        w=rhs/(L+beta+p)
        if j==0:
            out['first']=w.clone()
        if j==1:
            out['second']=w.clone()
            out['rhs']=rhs.clone()
            out['flip']=((a>=0)!=(z>=0)).double().mean(1)
        if j+1 in STEPS:
            r=(y-(K@w).abs()).square().mean(1,keepdim=True)
            m=Q@w
            sd=(c['sr']*r+1e-6).sqrt()
            folded=sd*math.sqrt(2/math.pi)*torch.exp(-.5*(m/sd).square())+m*torch.erf(m/(math.sqrt(2)*sd))
            calibrated=c['cal'][0]*folded+c['cal'][1]
            primary=m.abs() if kind=='hard' else calibrated
            out[f's{j+1}']=read(primary,r,n)
            if j==9: out['tenth']=w.clone()
            if j==99:
                out['alternative']=read(calibrated if kind=='hard' else m.abs(),r,n)
                out['raw']=primary
                out['rss']=r[:,0,:]
                out['r8']=read(primary[:,:,:8],r[:,:,:8],n)
                out['r1']=primary[:,:,0]
                out['last']=w
                out['mq']=m
    return out

def obstruction(full,reset,mu):
    assert torch.equal(full['first'],reset['first'])
    e=full['rhs']-reset['rhs']
    u=full['second']
    coeff=((e*u).sum(1)/u.square().sum(1).clamp_min(1e-30)).clamp_max(mu)
    length=e.norm(dim=1)
    return {'gap': (e-u*coeff[:,None,:]).norm(dim=1)/length.clamp_min(1e-30),
            'diff':length,'flip':full['flip'],'beta_star':mu-coeff}
