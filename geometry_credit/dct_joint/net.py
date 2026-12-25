from settings import *
from model import Mix,torch,nn,spec,fullsample,bitloss,math,loadset
class Solver(Mix):
    def __init__(self,init):
        super().__init__(init)
        self.hyper=nn.Parameter(torch.tensor([math.log(.5),math.log(4.),0.,-2.,0.,0.]))
        S=2*((torch.arange(512)[:,None]>>torch.arange(9))&1).float()-1
        self.register_buffer('S',S,persistent=False)
    def forward(self,sp,arm,trace=False,path=None):
        B,G,L,V,m,w,d,slope=sp
        h=self.hyper;v=self.v
        d=d+v[0].tanh()*slope
        r=B.T@d
        tau=h[0].clamp(-5,3).exp()
        kappa=h[1].clamp(-4,5).exp()
        X=m*self.S.T
        energy=(X*(r-.5*(G@X))).sum(1)
        prob=(energy/tau).softmax(1)
        mean=prob@self.S
        marg=((mean+1)*.5).clamp(1e-6,1-1e-6)
        if arm=='Posterior':return (marg,dict(post=marg)) if trace else marg
        centered=self.S-mean[:,None,:]
        C=centered.transpose(1,2)@(prob[:,:,None]*centered)
        diag=C.diagonal(dim1=1,dim2=2)
        I=torch.eye(9,dtype=B.dtype)
        P=torch.linalg.inv(I+kappa*(torch.diag_embed(diag) if arm=='Diag' else C))
        identity=I.expand_as(P)
        op=P if arm in ['Joint','Diag','DynJoint'] else (0.*identity if arm=='Reset' else identity)
        first=0.*identity if arm=='Reset' else identity
        gain=v[1].clamp(-5,5).exp()*(m+.05).pow(v[2].tanh())
        def solve(rhs,l):return V@((V.T@rhs)/(L+l))
        def read(a,c):
            en=((B@a-d)**2).sum(1)+v[4].clamp(-6,5).exp()*((a.abs()-m)**2).sum(1)
            weight=(-v[3].clamp(-5,5).exp()*en).softmax(1)
            chain=torch.sigmoid(gain*(a-c))
            return (chain*weight[:,None]).sum(2).clamp(1e-6,1-1e-6),chain,weight
        info={};ls=[]
        if arm not in ITER:
            l=.005+v[6].exp()
            a=solve(r+l*w if arm=='MultiClosed' else r,l)
            end=early=read(a,0.)
            beta=torch.zeros_like(end[0])
            if trace:info.update(p1=end[0],sd25=end[1].std(2,correction=0))
        else:
            base=m.square().mean(1,keepdim=True)+.01
            prev=base;history=0.
            dyn=arm in ['Dynamic','DynJoint']
            for j,(b,e,f,t,c) in enumerate(self.table.unbind(),1):
                res=(m-w.abs()).square().mean(1,keepdim=True)+.01
                l=.005+(b+e*torch.log(res/base)+f*torch.log(res/prev)).clamp(-7,3).exp() if path is None else path[j-1]
                prev=res
                if trace:ls.append(l)
                q=w+.95*c.tanh()*history if dyn else w-history
                target=m*torch.tanh(q/(.08+t.clamp(-6,3).exp()))
                old=w;w=solve(r+l*target,l)
                raw=w-old if dyn else .5*c.sigmoid()*(target-q)
                history=(first if j<=4 else op)@raw
                if trace and j==5 and arm=='Joint':
                    corr=G@history+l*history
                    direction=w-history-target
                    num=(corr*direction).sum(1)
                    den=direction.square().sum(1).clamp_min(1e-24)
                    dl=torch.maximum(num/den,-l[:,0])
                    norm=corr.norm(dim=1)
                    info['ratio']=(corr-dl[:,None]*direction).norm(dim=1)/norm.clamp_min(1e-20)
                    info['active']=norm>1e-10
                if j in [4,100] or (trace and j in [1,25]):
                    out=read(w,0. if dyn else v[5].sigmoid()*raw)
                    if j==4:early=out
                    if j==100:end=out
                    if j==1:info['p1']=out[0]
                    if j==25:info['sd25']=out[1].std(2,correction=0)
            g=self.gate
            beta=torch.sigmoid(g[0]+g[1]*early[1].std(2,correction=0)+g[2]*end[1].std(2,correction=0)+g[3]*(end[0]-early[0]).abs()
                               +g[4]*(2*end[0]-1).abs()+g[5]*torch.log1p(m[:,:,0])+h[2]*diag)
        mix=end[0]+beta*(early[0]-end[0])
        omega=torch.sigmoid(h[3]+h[4]*diag+h[5]*(mix-marg).abs())
        pred=(mix+omega*(marg-mix)).clamp(1e-6,1-1e-6)
        if not trace:return pred
        info.update(post=marg,var=diag,p4=early[0],a4=early[2],z4=early[1],p100=end[0],a100=end[2],z100=end[1],
                    beta=beta,omega=omega,mix=mix,P=P,path=torch.stack(ls) if ls else None)
        return pred,info
def restore(a,seed,init):
    key=f'{a}_{seed}_{init}'
    m=Solver(init).double()
    m.load_state_dict(torch.load(modelname(a,key),map_location='cpu',weights_only=True))
    return m
