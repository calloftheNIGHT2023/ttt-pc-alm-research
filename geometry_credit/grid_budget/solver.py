from grid import *
import torch,math
from torch import nn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def basis():
    D=np.diff(np.eye(N),axis=0)
    return np.linalg.eigh(J*(D.T@D))
class Solver(nn.Module):
    def __init__(self):
        super().__init__()
        self.table=nn.Parameter(torch.tensor([[math.log(.7),0.,0.,math.log(.7),0.]]*16))
        self.read=nn.Parameter(torch.tensor([[0.,0.]]*5))
        self.globals=nn.Parameter(torch.tensor([0.,math.log(.7)]))
        L,V=basis()
        self.register_buffer('V',torch.tensor(V),persistent=False)
        self.register_buffer('L',torch.tensor(L[:,None]+L[None,:]),persistent=False)
    def forward(self,y,w,arm,path=None,trace=False):
        f=y[:,None]*self.globals[0].clamp(-4,4).exp()
        V=self.V
        def solve(rhs,l):return V@((V.T@rhs@V)/(self.L+l))@V.T
        def output(q,i):
            a,b=self.read[i]
            p=torch.sigmoid(a.clamp(-5,5).exp()*q)
            if q.shape[1]==1:return p[:,0]
            x=2*p-1
            sim=(x[:,:,1:,:]*x[:,:,:-1,:]).sum((2,3))+(x[:,:,:,1:]*x[:,:,:,:-1]).sum((2,3))
            score=((x*f).sum((2,3))+J*sim)/N
            weight=(b.clamp(-5,4).exp()*score).softmax(1)
            return (weight[:,:,None,None]*p).sum(1)
        if arm in ['Closed','MultiClosed']:
            l=self.globals[1].clamp(-5,4).exp()
            sol=solve(f+l*w if arm=='MultiClosed' else f,l)
            return torch.stack([output(sol,i) for i in range(5)])
        prev=1.;hist=0.;old=w;pred=[];seq=[]
        for k,(b,e,h,t,c) in enumerate(self.table.unbind(),1):
            res=(1-w.abs()).square().mean((2,3),keepdim=True)+.05
            l=(b+e*res.log()+h*(res/prev).log()).clamp(-5,4).exp() if path is None else path[k-1]
            if trace:seq.append(l)
            prev=res
            q=w+.95*c.tanh()*(w-old) if arm=='Dynamic' else w-hist
            target=torch.tanh(q/t.clamp(-4,3).exp())
            raw=.5*c.sigmoid()*(target-q)
            old,w=w,solve(f+l*target,l)
            hist=raw if arm=='PC' else 0.
            if k in K:pred.append(output(w-raw if arm in ['PC','Local'] else w,len(pred)))
        val=torch.stack(pred)
        return (val,torch.stack(seq)) if trace else val
def loss(pred,ref):
    return nn.functional.binary_cross_entropy(pred.clamp(1e-7,1-1e-7),ref[None].expand_as(pred))
def load(a,key):
    m=Solver()
    m.load_state_dict(torch.load(R/a/(key+'.pt'),map_location='cpu',weights_only=True))
    return m.eval()
