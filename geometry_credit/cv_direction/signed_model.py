"""Signed local updates, shared support-only controller. No query labels."""
import math
import torch
from torch import nn
class Signed(nn.Module):
    def __init__(self,init='flat',steps=100):
        super().__init__()
        table=torch.zeros(steps,3)
        table[:,0]=-9.
        if init=='pulse':table[::10,0]=math.log(10.)
        self.table=nn.Parameter(table)
        # mu scaled by mean eigenvalue. Proximal activity factors .75 and .25, leakage .8.
        self.phi=nn.Parameter(torch.tensor([math.log(.1),0.,math.log(4.),math.log(3.),-math.log(3.),1.,0.,math.log(4.)]))
    def forward(self,sp,y,arm,path=None,trace=False):
        K,Q,w,L=sp[:4]
        v=self.phi
        scale=L.mean(1,keepdim=True)
        mu,p=scale*v[0].exp(),scale*v[1].exp()
        ell,lo,hi=v[2:5].sigmoid().unbind()
        intercept=v[5]*y.mean(1,keepdim=True)
        b=intercept.unsqueeze(2)
        y=y.unsqueeze(-1)
        prev=torch.ones_like(b)
        hist=float(arm=='Full')
        direct=(arm=='Direct')
        h=0.
        gammas=[]
        aux={}
        for j,(bias,d,f) in enumerate(self.table.unbind()):
            z=K@w+b
            r=(z-y).square().mean(1,keepdim=True)+1.e-6
            logits=bias+d*r.log()+f*(r/prev).log()
            prev=r
            if direct:
                logits=logits+(v[2]-math.log(4.))*torch.relu(1-y*z).mean(1,keepdim=True)
                eta=torch.sigmoid(v[3]+v[4]*(j/max(1,len(self.table)-1)))
            else:eta=float(arm!='Zero')
            gamma=scale*torch.exp(logits.clamp(-16.,5.)) if path is None else path[j]
            if direct:
                t=y.expand_as(z)
            else:
                a=z-h*hist
                k=torch.where(y*a<1,lo,hi)
                correction=k*(y-a)
                h=ell*correction
                t=a+correction+h
            rhs=K.mT@(t-b)+(p+eta*gamma)*w
            w=rhs/(L+mu+p+gamma)
            if trace:
                gammas.append(gamma)
                if j==0:aux['w1']=w
                if j==1:aux.update(rhs2=rhs,w2=w)
                if j==98:aux['before']=w
        rss=(K@w+b-y).square().mean(1)
        weights=torch.softmax(-v[7].exp()*rss,dim=1)
        chain=v[6].exp()*(Q@w+b)
        out=(chain*weights[:,None]).sum(2)
        if not trace:return out
        aux.update(rss=rss,weights=weights,chain=chain,path=torch.stack(gammas),w=w)
        return out,aux
