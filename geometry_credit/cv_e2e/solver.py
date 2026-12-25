"""Inference and differentiable recurrence. No access to images or query answers."""
import math
import torch
from torch import nn

class Solver(nn.Module):
    def __init__(self, init='flat', steps=100):
        super().__init__()
        table=torch.zeros(steps,3)
        table[:,0]=-9.
        if init=='pulse': table[::10,0]=math.log(10.)
        self.table=nn.Parameter(table)
        self.phi=nn.Parameter(torch.tensor([math.log(.01),0.,0.,0.,0.,0.,0.,math.log(4.)]))

    def forward(self,spec,y,keep,hard=False,replay=None,trace=False):
        K,Q,w,L=spec[:4]
        mu,c,g,prox,sr,gain,_,temp=self.phi.exp().unbind()
        offset=self.phi[6]
        scale=L.mean(1,keepdim=True)
        p=scale*prox
        y=y.unsqueeze(-1)
        power=y.square().mean(1,keepdim=True)+1e-6
        prev=power
        h=0.
        path=[]
        diag={}
        for j,(b,d,f) in enumerate(self.table.unbind()):
            z=K@w
            r=(y-z.abs()).square().mean(1,keepdim=True)
            if replay is None:
                logits=b+d*torch.log((r+1e-6)/power)+f*torch.log((r+1e-6)/prev)
                beta=mu+scale*logits.clamp(-16,5).exp()
            else:
                beta=replay[j]
            prev=r+1e-6
            a=z-h*keep
            pos=((2*y+a)/3).clamp_min(0)
            neg=((-2*y+a)/3).clamp_max(0)
            delta=(neg.abs()-y).square()-(pos-y).square()+.5*((neg-a).square()-(pos-a).square())
            prob=(delta>=0).to(w.dtype) if hard else torch.sigmoid(delta/(c*r+1e-6))
            s=prob*pos+(1-prob)*neg
            h=(h*keep+s-z)/(1+g*r)
            rhs=K.mT@(s+h)+p*w
            w=rhs/(L+p+beta)
            if trace:
                path.append(beta)
                if j==0: diag['first']=w
                if j==1: diag.update(second=w,rhs=rhs)
        r=(y-(K@w).abs()).square().mean(1,keepdim=True)
        m=Q@w
        sd=(sr*r+1e-6).sqrt()
        raw=gain*(sd*math.sqrt(2/math.pi)*torch.exp(-.5*(m/sd).square())+m*torch.erf(m/(math.sqrt(2)*sd)))+offset
        weights=torch.softmax(-temp*(r/r.amin(-1,keepdim=True).clamp_min(1e-12)-1),-1)
        pred=(weights*raw).sum(-1)
        if trace:
            diag.update(raw=raw,rss=r[:,0],weights=weights[:,0],path=torch.stack(path))
            return pred,diag
        return pred
