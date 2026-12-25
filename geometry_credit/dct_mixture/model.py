from common import *
from solver_dct import torch,nn,DCT,spec,bitloss,fullsample,loadset,math
def make(arm,seed,init):
    obj=Mix(init).double()
    miss=obj.load_state_dict(torch.load(ck(arm,seed,init),weights_only=True,map_location='cpu'),strict=False)
    assert list(miss.missing_keys)==(['gate'] if arm not in TRAIN else []) and not miss.unexpected_keys
    return obj
class Mix(DCT):
    def __init__(self,init='flat'):
        super().__init__(init)
        self.gate=nn.Parameter(torch.tensor([-1.,0.,0.,0.,0.,0.]))
    def forward(self,sp,arm,trace=False,path=None):
        B,G,L,V,m,w,d,slope=sp
        v=self.v
        old=arm.startswith('Old')
        arm=arm.removeprefix('Old')
        d=d+v[0].tanh()*slope
        r=B.T@d
        factor=v[1].clamp(-5,5).exp()*(m+.05).pow(v[2].tanh())
        def solve(rhs,l):return V@((V.T@rhs)/(L+l))
        def read(w,cur):
            energy=((B@w-d)**2).sum(1)+v[4].clamp(-6,5).exp()*((w.abs()-m)**2).sum(1)
            weight=torch.softmax(-v[3].clamp(-5,5).exp()*energy,dim=1)
            chain=torch.sigmoid(factor*(w-cur))
            return (chain*weight[:,None]).sum(2).clamp(1e-6,1-1e-6),chain,weight
        info={};saved=[]
        def record(j,w,q,readout):
            p,u,a=readout
            info['p'+str(j)]=p
            info['sd'+str(j)]=u.std(2,correction=0)
            info['q'+str(j)]=q.std(2,correction=0)
            if j==100:info.update(chain=u,weight=a)
        if arm in CLOSED:
            l=.005+v[6].exp()
            w=solve(r+l*w if arm=='MultiClosed' else r,l)
            a=read(w,0.)
            if trace:
                for j in STEPS:record(j,w,w,a)
                info['gate']=torch.zeros_like(a[0])
                return a[0],info
            return a[0]
        base=m.square().mean(1,keepdim=True)+.01
        prev=base
        h=0.;delta=0.
        measure=arm in ['Full','Shared','Reset']
        compression=[]
        for j,(b,e,f,t,c) in enumerate(self.table.unbind(),1):
            res=(m-w.abs()).square().mean(1,keepdim=True)+.01
            lam=.005+(b+e*(res/base).log()+f*(res/prev).log()).clamp(-7,3).exp() if path is None else path[j-1]
            prev=res
            if trace:saved.append(lam)
            q=w-h if measure else w+.95*c.tanh()*delta
            target=m*torch.tanh(q/(.08+t.clamp(-6,3).exp()))
            before=w
            w=solve(r+lam*target,lam)
            if measure:
                raw=.5*c.sigmoid()*(target-q)
                h=0. if arm=='Reset' else raw.mean(2,keepdim=True) if arm=='Shared' and j>4 else raw
                if trace:
                    V0=w-w.mean(2,keepdim=True)
                    R0=raw-raw.mean(2,keepdim=True)
                    gain=(2*V0*R0-R0.square()).sum((1,2))
                    if j==5 or j==100:
                        check=V0.square().sum((1,2))-(V0-R0).square().sum((1,2))
                        torch.testing.assert_close(gain,check,rtol=1e-8,atol=1e-10)
                    compression.append(torch.stack([gain,V0.square().sum((1,2))],1))
            else:
                delta=w-before
                if arm=='DynamicMean' and j>4:delta=delta.mean(2,keepdim=True)
            if j in (4,100) or (trace and j in STEPS):
                a=read(w,v[5].sigmoid()*raw if measure else 0.)
                if j==4:early=a
                if trace:record(j,w,w-h if measure else w,a)
        p4,z,_=early
        end,u,_=a
        if old:
            beta=torch.zeros_like(end)
        else:
            g=self.gate
            beta=torch.sigmoid(g[0]+g[1]*z.std(2,correction=0)+g[2]*u.std(2,correction=0)+g[3]*(p4-end).abs()
                               +g[4]*(2*end-1).abs()+g[5]*torch.log1p(m[:,:,0]))
        p=(end+beta*(p4-end)).clamp(1e-6,1-1e-6)
        if trace:
            info.update(gate=beta,path=torch.stack(saved))
            if measure:info['compression']=torch.stack(compression,1)
            return p,info
        return p
