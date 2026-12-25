"""Independent per-query retrieval of stored local credit. No query labels."""
import math,torch
from torch import nn
from torch.nn.functional import normalize
ARMS=['Full','Reset','Observer','Direct','Linear','Closed','ClosedRead','Weighted','Kernel']
DYN=['Full','Reset','Observer','Direct','Linear']
STEPS=[2,4,8,16]
def cos(A,B):
    return normalize(A,dim=-1)@normalize(B,dim=-1).mT
def design(K,y):
    return torch.cat([torch.ones_like(y[:,:,None]),y[:,:,None],K],2)
def orth(K,y,d):
    U,S,V=torch.linalg.svd(design(K,y),full_matrices=False)
    P=U*(S>1e-10*S[:,:1])[:,None,:]
    return d-P@(P.mT@d)
class Head(nn.Module):
    def __init__(self,init='flat'):
        super().__init__()
        table=torch.zeros(100,3)
        table[:,0]=-9.
        if init=='pulse':table[::10,0]=math.log(10.)
        self.table=nn.Parameter(table)
        self.v=nn.Parameter(torch.tensor([math.log(.1),0.,math.log(4.),math.log(3.),-math.log(3.),1.,0.,math.log(4.)]))
        self.read=nn.Parameter(torch.tensor([math.log(8.),1.,0.,1.,0.,0.,0.,0.]))
        self.ctrl=nn.Parameter(torch.tensor([0.,math.log(3.),-math.log(3.)]))
        self.wgt=nn.Parameter(torch.zeros(3))
        self.mix=nn.Parameter(torch.zeros(1))
    def forward(self,sp,y,arm,trace=False,off=False,observer_reset=False):
        K,Q,w,L=sp
        v=self.v
        scale=L.mean(1,keepdim=True)
        mu,p=scale*v[0].exp(),scale*v[1].exp()
        ell,lo,hi=v[2:5].sigmoid().unbind()
        b=v[5]*y.mean(1,keepdim=True).unsqueeze(2)
        yy=y.unsqueeze(-1)
        gain=v[6].exp()
        tau=self.read[0].clamp(-3,5).exp()
        if arm=='Kernel':
            mix=self.mix[0].sigmoid()
            a=K.square().sum(2).mean(1)[:,None,None]
            def gram(x):
                return mix*torch.exp(tau*(cos(x,K)-1))+(1-mix)*(x@K.mT)/a
            C=gram(K)
            coef=torch.linalg.solve(C+v[0].exp()*torch.eye(128,dtype=y.dtype),yy-b)
            return (gain*(gram(Q)@coef+b)).squeeze(-1)
        direct=arm in ['Observer','Direct','Linear']
        side=arm in ['Full','Reset','Observer','ClosedRead','Weighted']
        closed=arm in ['Closed','ClosedRead','Weighted']
        if closed:
            if arm=='Weighted':
                lengths=K.square().sum(2)
                align=(cos(K,K)@yy)*yy/8
                start=yy*(K@w.mean(2,keepdim=True)+b)
                c=self.wgt
                D=(c[0]*start+c[1]*(lengths/lengths.mean(1,keepdim=True)-1).unsqueeze(2)+c[2]*align).clamp(-4,4).exp()
                D=D/D.mean(1,keepdim=True)
                wc=torch.linalg.solve(K.mT@(K*D)+mu*torch.eye(64,dtype=y.dtype),K.mT@(D*(yy-b)))
            else:wc=(K.mT@(yy-b))/(L+mu)
            if arm=='Closed':return (gain*(Q@wc+b)).squeeze(2)
            zc=K@wc+b
        h=0.
        prev=torch.ones_like(b)
        snap=[]
        for j in range(16 if closed else 100):
            z=zc if closed and j else K@w+b
            if side and (arm in ['Full','Reset'] or j<16):
                a=z if arm=='Reset' or observer_reset else z-h
                k=torch.where(yy*a<1,lo,hi)
                corr=k*(yy-a)
                h=ell*corr
                if j+1 in STEPS:snap.append(h*((1-ell*lo)/(ell*lo)))
            if closed:continue
            r=(z-yy).square().mean(1,keepdim=True)+1.e-6
            bias,d,f=self.table[j].unbind()
            u=bias+d*r.log()+f*(r/prev).log()
            prev=r
            if direct:
                u=u+self.ctrl[0]*torch.relu(1-yy*z).mean(1,keepdim=True)
                eta=torch.sigmoid(self.ctrl[1]+self.ctrl[2]*(j/99))
            else:eta=1.
            gamma=scale*u.clamp(-16,5).exp()
            t=yy.expand_as(z) if direct or off else a+corr+h
            w=(K.mT@(t-b)+(p+eta*gamma)*w)/(L+mu+p+gamma)
        if closed:w=wc.expand(-1,-1,32)
        resid=yy-b-K@w
        weights=torch.softmax(-v[7].exp()*resid.square().mean(1),1)
        def avg(x):return (x*weights[:,None,:]).sum(2,keepdim=True)
        lin=gain*(Q@avg(w)+b)
        if arm=='Linear':return lin.squeeze(2)
        A=torch.softmax(tau*cos(Q,K),dim=2)
        basic=self.read[1]*yy+self.read[2]*avg(resid)
        credit=torch.zeros_like(basic)
        if side:
            blend=self.read[4:8].softmax(0)
            credit=self.read[3]*sum(a*avg(s) for a,s in zip(blend,snap))
        out=lin+A@(basic+credit)
        if not trace:return out.squeeze(2)
        comp=orth(K,y,credit)
        detail=dict(weights=weights,w=w,basic=basic,credit=credit,lin=lin,orth=comp,extra=A@comp,
                    nohist=lin+A@basic,tau=tau.expand(len(K)),A=A)
        return out.squeeze(2),detail
