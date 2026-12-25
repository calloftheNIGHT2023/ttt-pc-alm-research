from ratings import *
import torch,math
from torch import nn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def ten(x):return torch.as_tensor(x,dtype=torch.float32)
def inp(a):return tuple(ten(a[k]) for k in ('x','y','w'))
def geom(x,y,spec=True):
    g=x.mT@x
    f=y[:,None]@x
    L,V=torch.linalg.eigh(g) if spec else (None,None)
    return x,y,g,f,L,V
def apply(u,z,base):
    return (base+(u[...,:1]+(u[...,1:].unsqueeze(-2)@z.mT).squeeze(-2))).clamp(1,5)
def kernel(g,f,V,L,l,t):
    return (((f+l*t)@V)/(L[:,None].clamp_min(0)+l))@V.mT
def bpstep(msg,h,j):
    cavity=h[:,:, :,None]+msg.sum(2)[:,:,:,None]-msg.mT
    return ((cavity.tanh()*j.tanh()).clamp(-.99999,.99999)).atanh()
def model(arm):
    torch.manual_seed(1219404)
    return Net(arm)
class Net(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.read=nn.Parameter(torch.zeros(4,3))
        if arm in CORE+['MF','DenseBP']:
            self.tab=nn.Parameter(torch.tensor([[math.log(.7),0.,0.,math.log(1.25),0.,0.]]*8))
        if arm in ['Closed','MultiClosed','MLP','Diagonal']:
            self.loglam=nn.Parameter(torch.full((D if arm=='Diagonal' else 1,),math.log(.7)))
        if arm=='MLP':
            self.head=nn.Sequential(nn.Linear(D,64),nn.Tanh(),nn.Linear(64,D))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
    def forward(self,A,w,Kmax=8,trace=False,force=None,path=None,allsteps=True):
        x,y,g,f,L,V=A
        arm=force or self.arm
        def read(u,i):
            gain,offset,temp=self.read[i]
            e=-.5*(u@x.mT-y[:,None]).square().sum(-1)
            p=(temp.clamp(-4,4).exp()*e).softmax(1)
            m=(p[...,None]*u).sum(1)
            return torch.cat([offset.expand(len(w),1),gain.clamp(-4,4).exp()*m],1)
        def solve(l,t):return kernel(g,f,V,L,l,t)
        if arm in ['Closed','MultiClosed','MLP','Diagonal','ALS','Bias']:
            if arm=='Bias':
                u=torch.zeros_like(f)
                u[:,:,0]=y.sum(1,keepdim=True)/(17*x[:,0,:1])
            elif arm in ['Diagonal','ALS']:
                lam=self.loglam.clamp(-8,8).exp() if arm=='Diagonal' else self.alslam
                u=torch.linalg.solve(g+torch.diag(lam),f.mT).mT
            else:
                l=self.loglam.clamp(-5,4).exp()
                u=solve(l,w if arm=='MultiClosed' else 0.)
                if arm=='MLP':u=u+self.head(u)
            return torch.stack([read(u,i) for i,k in enumerate(K) if k<=Kmax and (allsteps or k==Kmax)])
        out=[];seq=[];stats=[];h=0.;old=w;prev=1.
        if arm in ['MF','DenseBP']:
            j=-(g-torch.diag_embed(g.diagonal(dim1=1,dim2=2)))[:,None]
            if arm=='DenseBP':msg=j*w[...,None]
        for step in range(Kmax):
            b,r,s,T,c,d=self.tab[step]
            temp=T.clamp(-4,3).exp()
            if arm in ['MF','DenseBP']:
                damp=c.sigmoid()
                if arm=='MF':
                    w=damp*w+(1-damp)*((f+(w@j[:,0]))/temp).tanh()
                else:
                    msg=damp*msg+(1-damp)*bpstep(msg,f/temp,j/temp)
                    w=(f/temp+msg.sum(2)).tanh()
                u=w
            else:
                res=(1-w.abs()).square().mean(-1,keepdim=True)+.05
                l=(b+r*res.log()+s*(res/prev).log()).clamp(-5,4).exp() if path is None else path[step]
                prev=res
                q=w-h if arm=='PC' else w+.95*d.tanh()*(w-old) if arm in ['Dynamic','Hybrid'] else w
                t=(q/temp).tanh()
                raw=.5*c.sigmoid()*(t-q)
                old,w=w,solve(l,t)
                h=raw if arm=='PC' else 0.
                u=w-raw if arm in ['PC','Local','Hybrid'] else w
                if trace:
                    seq.append(l)
                    stats.append(torch.stack([q.abs().mean(),(t.abs()>.99).float().mean(),raw.square().mean().sqrt(),l.mean(),temp]))
            if step+1 in K and (allsteps or step+1==Kmax):out.append(read(u,K.index(step+1)))
        ans=torch.stack(out)
        return (ans,torch.stack(seq),torch.stack(stats)) if trace else ans
def load(arm,seed):
    name='PC' if arm in ['Cut','Recalc'] else arm
    m=model(name)
    if name in LEARN:
        m.load_state_dict(torch.load(R/'train'/f'{name}_{seed}.pt',map_location='cpu',weights_only=True))
    if name=='ALS':
        m.alslam=ten(np.r_[5.,np.full(42,10.)]*np.load(R/'input'/'fixed.npz')['scale']**2)
    return m.eval()
def spec(a):return a in CORE+['MultiClosed','Closed','MLP','Cut','Recalc']
