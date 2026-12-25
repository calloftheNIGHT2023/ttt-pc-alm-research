from blocks import *
import torch,math
from torch import nn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def spec(x,j,fp=False,top=False):
    B=geometry()[1]
    if top:B=B[:8]
    G=B.T@B
    L,V=np.linalg.eigh(G)
    m=x['m'][j]
    d=x['d'][j,:len(B)]
    slope=x['grad'][j,:len(B)]
    return tuple(torch.as_tensor(a,dtype=torch.float32 if fp else torch.float64) for a in
            (B,G,L[:,None],V,m[:,:,None],x['W'][j],d[:,:,None],slope[:,:,None]))
def loadset(p):
    with np.load(p) as z:return dict(z)
def bitloss(p,Y):
    active=(Y!=0)
    prob=torch.where(Y>0,p,1-p)
    return -torch.log2(prob.clamp_min(1e-6))[active].sum()/active.sum().clamp_min(1)
def fullsample(x,j,fp=False):
    return spec(x,j,fp),torch.as_tensor(x['Y'][j],dtype=torch.float32 if fp else torch.float64)
def restore(p):
    m=DCT().double()
    m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
    return m
class DCT(nn.Module):
    def __init__(self,init='flat',steps=100):
        super().__init__()
        # penalty, residual and relative feedback, softness, leak/momentum
        t=torch.zeros(steps,5)
        t[:,0]=math.log(.2)
        if init=='pulse':t[::10,0]=math.log(.65)
        t[:,3]=math.log(.32)
        t[:,4]=0.
        self.table=nn.Parameter(t)
        # extrapolation, gain, magnitude exponent, chain energy, consistency, current center blend, log direct ridge
        self.v=nn.Parameter(torch.tensor([0.,0.,0.,0.,-1.,-1.,math.log(.2)]))
    def forward(self,sp,arm,trace=False,path=None,perm=False,noext=False):
        B,G,L,V,m,w,d,slope=sp
        v=self.v
        d=d+(0. if noext else v[0].tanh())*slope
        r=B.T@d
        gain=v[1].clamp(-5,5).exp()
        factor=(m+.05).pow(v[2].tanh())
        if arm=='Enum':
            bits=((torch.arange(512)[:,None]>>torch.arange(9))&1).to(m.dtype)
            branches=m*(2*bits.T-1)
            logits=-((B@branches-d)**2).sum(1)*gain
            prob=logits.softmax(1)@bits
            return prob.clamp(1e-6,1-1e-6)
        prev=m.square().mean(1,keepdim=True)+.01
        base=prev
        h=0.;oldw=w;gamma=0.
        saved=[];current=0.
        def solve(rhs,l):return V@((V.T@rhs)/(L+l))
        if arm=='Closed':
            w=solve(r,.005+v[6].exp())
            return torch.sigmoid(gain*factor*w).squeeze(-1).clamp(1e-6,1-1e-6)
        if arm=='MultiClosed':
            l=.005+v[6].exp()
            w=solve(r+l*w,l)
        else:
            for j,(b,e,f,t,c) in enumerate(self.table.unbind()):
                res=(m-w.abs()).square().mean(1,keepdim=True)+.01
                lam=.005+(b+e*(res/base).log()+f*(res/prev).log()).clamp(-7,3).exp() if path is None else path[j]
                prev=res
                if trace:saved.append(lam)
                temp=.08+t.clamp(-6,3).exp()
                if arm=='MeanField':
                    interference=G@w-G.diag()[:,None]*w
                    expected=m*torch.tanh(m*(r-interference)/temp)
                    damping=torch.sigmoid(c-lam)
                    w=w+damping*(expected-w)
                    continue
                if arm=='Dynamic':
                    q=w+.95*c.tanh()*(w-oldw)
                elif arm=='Full':
                    q=w-h
                else:q=w
                target=m*torch.tanh(q/temp)
                if arm in ['Full','Reset']:
                    h=.5*c.sigmoid()*(target-q)
                    if perm:h=h.roll(1,dims=1)
                oldw,w=w,solve(r+lam*target,lam)
            if arm in ['Full','Reset']:current=v[5].sigmoid()*h
        energy=((B@w-d)**2).sum(1)+v[4].clamp(-6,5).exp()*((w.abs()-m)**2).sum(1)
        weights=torch.softmax(-v[3].clamp(-5,5).exp()*energy,dim=1)
        chain=torch.sigmoid(gain*factor*(w-current))
        p=(weights[:,None]*chain).sum(2).clamp(1e-6,1-1e-6)
        if not trace:return p
        return p,dict(w=w,weights=weights,path=torch.stack(saved) if saved else None,chain=chain)
