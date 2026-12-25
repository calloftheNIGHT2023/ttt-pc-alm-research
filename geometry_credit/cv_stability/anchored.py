from common import *
from gate import cap
def anchored(m,sp,y,keep,trace=False,inspect=None,anchor=True):
    K,Q,w,L=sp
    mu,c,g,prox,sr,gain,_,temp=m.phi.exp().unbind()
    scale=L.mean(1,keepdim=True)
    p=scale*prox
    y=y.unsqueeze(-1)
    power=y.square().mean(1,keepdim=True)+1e-6
    prev=power
    h=0.
    for j,(b,d,f) in enumerate(m.table.unbind()):
        z=K@w
        r=(y-z.abs()).square().mean(1,keepdim=True)
        logits=b+d*torch.log((r+1e-6)/power)+f*torch.log((r+1e-6)/prev)
        beta=mu+scale*logits.clamp(-16,5).exp()
        prev=r+1e-6
        a=z-h*keep
        pos=((2*y+a)/3).clamp_min(0)
        neg=((-2*y+a)/3).clamp_max(0)
        delta=(neg.abs()-y).square()-(pos-y).square()+.5*((neg-a).square()-(pos-a).square())
        prob=torch.sigmoid(delta/(c*r+1e-6))
        s=prob*pos+(1-prob)*neg
        s=cap(s,a,r,power,"r2")
        h=(h*keep+s-z)/(1+g*r)
        rhs=K.mT@(s+h)+(p+(beta-mu)*int(anchor))*w
        new=rhs/(L+p+beta)
        if inspect is not None:
            with torch.no_grad():
                after=(y-(K@new).abs()).square().mean(1,keepdim=True)
                inspect.append([r.mean().item(),after.mean().item(),((w-new).norm(dim=1)/w.norm(dim=1).clamp_min(1e-15)).mean().item(),
                                ((beta-mu)/scale).mean().item(),(r/power>.25).double().mean().item()])
        w=new
    r=(y-(K@w).abs()).square().mean(1,keepdim=True)
    mq=Q@w
    sd=(sr*r+1e-6).sqrt()
    raw=gain*(sd*math.sqrt(2/math.pi)*torch.exp(-.5*(mq/sd).square())+mq*torch.erf(mq/(math.sqrt(2)*sd)))+m.phi[6]
    weights=torch.softmax(-temp*(r/r.amin(-1,keepdim=True).clamp_min(1e-12)-1),-1)
    pred=(weights*raw).sum(-1)
    if trace:return pred,raw,r[:,0],weights[:,0]
    return pred

def checks(B,X,seed):
    sp,y,T=unpack(X,B,128,old.gen(seed,128))
    K,Q,W,L=sp
    report={}
    for keep in [0,1]:
        m=Solver('pulse',steps=7).double()
        def obj():return loss(anchored(m,sp,y,keep),T).mean()
        obj().backward()
        for name,z,k in [('gain',m.phi,5),('g',m.phi,2),('slope',m.table,(0,1)),('p',m.phi,3)]:
            ad=z.grad[k].item()
            with torch.no_grad():
                x=z[k].item()
                z[k]=x+1e-7
                hi=obj().item()
                z[k]=x-1e-7
                lo=obj().item()
                z[k]=x
            fd=(hi-lo)/2e-7
            assert abs(ad-fd)<1e-5 and abs(ad)>1e-12,(ad,fd)
            report[str(keep)+name]=[ad,fd]
    with torch.no_grad():
        m=Solver('pulse',steps=1).double()
        _,_,r0,_=anchored(m,sp,y,1,True)
        y=y.unsqueeze(2)
        a=K@W
        r=(a.abs()-y).square().mean(1,keepdim=True)
        pos=((2*y+a)/3).clamp_min(0)
        neg=((-2*y+a)/3).clamp_max(0)
        def E(s):return (s.abs()-y).square()+.5*(s-a).square()
        s=neg+(pos-neg)*torch.sigmoid((E(neg)-E(pos))/(r+1e-6))
        s=cap(s,a,r,y.square().mean(1,keepdim=True)+1e-6,'r2')
        t=s+(s-a)/(1+r)
        M=K.mT@K
        sc=M.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]
        C=sc*(1+m.table[0,0].exp())
        lhs=M+(C+m.phi[0].exp())*torch.eye(64,dtype=K.dtype)
        pred=K@torch.linalg.solve(lhs,K.mT@t+C*W)
        gap=(r0-(pred.abs()-y).square().mean(1)).abs().max().item()
        assert gap<1e-10
        report['solve']=gap
    return report
def fit(C,root,seed):
    assert seed in S
    assert not (root/'validation').exists() and not (root/'prediction').exists()
    d=root/f'anchor{seed}'
    d.mkdir(exist_ok=False)
    tr=prior(C)
    verify(root/'screen')
    write(d/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['ANCHOR.md','anchored.py','PROTOCOL.md','common.py','gate.py']},prior=sha(tr/'manifest.json')))
    B,X=training(C)
    write(d/'preflight.json',checks(B,X,seed))
    print('passed',seed,flush=True)
    fails=[]
    for init in ['flat','pulse']:
        streams=old.gen(seed,128)
        models=[Solver(init),Solver(init)]
        opts=[torch.optim.Adam(m.parameters(),lr=.02) for m in models]
        active={0,1}
        tic=time.perf_counter()
        for j in range(1,193):
            sp,y,Y=unpack(X,B,128,streams,True)
            for keep in [j%2,1-j%2]:
                if keep not in active:continue
                m,opt=models[keep],opts[keep]
                mode=['Reset','Full'][keep]
                key=f'{seed}_anchor_{mode}_{init}'
                t0=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                obj=loss(anchored(m,sp,y,keep),Y).mean()
                obj.backward()
                grad=vec(m)
                norm=torch.nn.utils.get_total_norm([p.grad for p in m.parameters()])
                if not torch.isfinite(norm) or not torch.isfinite(obj):
                    active.remove(keep)
                    fails.append(dict(key=key,step=j,grad=str(norm.item()),nmse=str(obj.item())))
                    write(d/(key+'_failure.json'),fails[-1])
                    continue
                opt.step()
                row=dict(seed=seed,init=init,arm='anchor',method=mode,step=j,nmse=obj.item(),grad=float(norm),
                     phi=grad[-8:].tolist(),schedule=grad[:-8].norm().item(),wall=time.perf_counter()-t0)
                with (d/'train.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
                if j%48==0:torch.save(m.state_dict(),d/f'{key}_{j:03}.pt')
            if j%48==0:print(seed,init,j,round(time.perf_counter()-tic,1),flush=True)
    write(d/'failures.json',fails)
    seal(d)
if __name__=='__main__':fit(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
