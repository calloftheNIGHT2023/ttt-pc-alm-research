from data_uwb import *
import torch,math
from torch import nn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def norm(x):return torch.linalg.vector_norm(x,dim=-1,keepdim=True)
def unit(x):
    n=norm(x)
    return torch.where(n>1e-10,x/n.clamp_min(1e-10),x.new_tensor([1.,0.,0.]))
def inputs(a,ix=slice(None)):return tuple(torch.as_tensor(a[k][ix],dtype=torch.float64) for k in ['A','Y','Q'])
def start(A,y):
    a,b,c=A[:,:3].unbind(1)
    e=unit(b-a);n=unit(torch.linalg.cross(e,c-a));f=torch.linalg.cross(n,e)
    s=lambda v:(v*v).sum(-1,keepdim=True)
    u=(y[:,0:1]**2-y[:,1:2]**2+s(b-a))/(2*norm(b-a))
    v=((y[:,0:1]**2-y[:,2:3]**2+s(c-a))/2-u*((c-a)*e).sum(-1,keepdim=True))/((c-a)*f).sum(-1,keepdim=True).clamp_min(1e-10)
    p=a+u*e+v*f
    h2=(y[:,:3]**2-s(A[:,:3]-p[:,None]).squeeze(-1)).mean(1,keepdim=True)
    h=h2.clamp(.15**2,16).sqrt()
    origin=A[:,:3].mean(1)
    p=origin+(p-origin)*(6./norm(p-origin).clamp_min(6.))
    plus=torch.stack([p+h*n,p-h*n,p+.5*h*n,p-.5*h*n,p+1.5*h*n,p-1.5*h*n,p+.35*e+h*n,p+.35*e-h*n],1)
    return plus,n,h2
def algebra(A,y):
    origin=A.mean(1,keepdim=True);x=A-origin
    b=((x*x).sum(-1)-y**2)*.5
    b=b-b.mean(1,keepdim=True)
    return origin,x.mT@x,(b[:,None]@x)
def radial(q,A,y):
    diff=q-A[:,None]
    length=norm(diff)
    d=y[:,None,:,None]-length
    return d*torch.where(length>1e-10,diff/length.clamp_min(1e-10),diff.new_tensor([1.,0.,0.])),d
def read(w,A,y,Q,temp):
    err=(norm(w[:,:,None]-A[:,None]).squeeze(-1)-y[:,None]).square().mean(-1)
    p=(-err/temp).softmax(1)
    z=norm(w[:,:,None]-Q[:,None]).squeeze(-1)
    return (p[:,:,None]*z).sum(1),(p[:,:,None]*w).sum(1),p
class Solver(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.temps=nn.Parameter(torch.full((4,),math.log(.04),dtype=torch.float64))
        if name in CORE+['GN','Robust','LM']:
            table=[-3.,0.,1.4,.8,.8,0.,0.]
            if name in ['GN','Robust','LM']:table=[-2.3,0.,1.4,.8,.8,0.,math.log(.25)]
            self.ctrl=nn.Parameter(torch.tensor([table]*8,dtype=torch.float64))
        if name in ['Closed','Multi']:self.lam=nn.Parameter(torch.tensor(-1.,dtype=torch.float64))
    def forward(self,A,y,Q,Kmax=8,force=None,path=None,trace=False,allsteps=True):
        arm=force or self.name
        w0=start(A,y)[0]
        w=w0;old=w0
        h=0.;prev=1.;outputs=[];seq=[];hist=[]
        def emit(w,k):
            if k in K and (allsteps or k==Kmax):
                tau=self.temps[K.index(k)].clamp(-8,2).exp()
                outputs.append(read(w,A,y,Q,tau))
        if arm in ['Closed','Multi','Mirror']:
            if arm!='Mirror':
                c,g,f=algebra(A,y);l=self.lam.clamp(-10,5).exp()
                rhs=f+l*(w0-c) if arm=='Multi' else f
                w=c+torch.linalg.solve(g+l*torch.eye(3,dtype=g.dtype),rhs.mT).mT
            for k in K:
                if k<=Kmax:emit(w,k)
        else:
            for i in range(Kmax):
                b,v,t,c,d,m,r=self.ctrl[i]
                beta=t.sigmoid();alpha=c.sigmoid()
                lam=(b+v*(prev if i else 0.)).clamp(-9,3).exp() if path is None else path[i]
                if trace:seq.append(lam.expand(len(w),w.shape[1],1))
                if arm in ['GN','LM','Robust']:
                    delta=w[:,:,None]-A[:,None];j=unit(delta)
                    residual=y[:,None,:,None]-norm(delta)
                    wt=1/(1+(residual/r.clamp(-5,2).exp())**2) if arm=='Robust' else 1.
                    vec=(j.mT@(residual*wt))
                    mat=j.mT@(j*wt)+lam[...,None]*torch.eye(3,dtype=w.dtype)
                    step=torch.linalg.solve(mat,vec).squeeze(-1)
                    w=w+(beta*1.3 if arm!='LM' else 1.)*step
                else:
                    mom=.95*m.tanh()*(w-old) if arm in ['Global','Weighted','Free'] else 0.
                    q=(w+mom)[:,:,None]-h
                    E,residual=radial(q,A,y)
                    if arm=='Weighted':
                        wt=(-r.sigmoid()*residual.abs()/.2).softmax(2)
                        avg=(wt*E).sum(2)
                    else:avg=E.mean(2)
                    new=(w+beta*avg+lam*w0)/(1+lam)
                    if arm=='PC' or arm=='Cut':
                        activity=q+beta*E
                        h=alpha*(h+activity-new[:,:,None])
                        if arm=='Cut':h=h.mean(2,keepdim=True)
                    elif arm in ['Vector','Free']:
                        h=alpha*(w-new)[:,:,None]+(d.sigmoid() if arm=='Free' else alpha)*beta*E
                    elif arm in ['Global','Weighted']:
                        h=(alpha*(w-new)+d.sigmoid()*beta*avg)[:,:,None]
                    else:h=0.
                    if trace:hist.append(new)
                    old,w=w,new
                prev=(residual.square().mean(2)+.01).log()
                emit(w,i+1)
        predictions,positions,weights=zip(*outputs)
        ans=(torch.stack(predictions),torch.stack(positions))
        if trace:return ans,seq,torch.stack(hist),torch.stack(weights)
        return ans
def trained(name,seed):
    base='PC' if name in ['Cut','Zero','Copy'] else name
    m=Solver(base)
    if base!='LM':
        m.load_state_dict(torch.load(R/'train'/f'{base}_{seed}.pt',weights_only=True,map_location='cpu'))
    return m.eval()
