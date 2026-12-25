"""Derivative interventions, exclusively on train images."""
from common import *

def probe(model,sp,y,keep,how):
    K,Q,w,L=sp
    mu,c,g,prox,sr,gain,_,temp=model.phi.exp().unbind()
    scale=L.mean(1,keepdim=True)
    p=scale*prox
    y=y.unsqueeze(-1)
    power=y.square().mean(1,keepdim=True)+1e-6
    prev=power
    h=0.
    series=[]
    for j,(b,d,f) in enumerate(model.table.unbind()):
        z=K@w
        r=(y-z.abs()).square().mean(1,keepdim=True)
        if how=='stat': r=r.detach()
        logits=b+d*torch.log((r+1e-6)/power)+f*torch.log((r+1e-6)/prev)
        beta=mu+scale*logits.clamp(-16,5).exp()
        prev=r+1e-6
        if how=='history' and j: h=h.detach()
        a=z-h*keep
        pos=((2*y+a)/3).clamp_min(0)
        neg=((-2*y+a)/3).clamp_max(0)
        delta=(neg.abs()-y).square()-(pos-y).square()+.5*((neg-a).square()-(pos-a).square())
        if how=='branch':delta=delta.detach()
        tau=c*r+1e-6
        if how=='warm':tau=tau+.25*y.square()
        prob=torch.sigmoid(delta/tau)
        s=prob*pos+(1-prob)*neg
        if isinstance(how,float):s=torch.clamp(s,min=-how*a.abs(),max=how*a.abs())
        h=(h*keep+s-z)/(1+g*r)
        w=(K.mT@(s+h)+p*w)/(L+p+beta)
        w.retain_grad()
        h.retain_grad()
        with torch.no_grad():
            base=(prob*(a>=-2*y)+(1-prob)*(a<=2*y))/3
            D=base+prob*(1-prob)*(pos-neg).square()/tau
            if isinstance(how,float):D=torch.where(s.abs()>=how*a.abs(),how,D)
            chi=(1-D).abs()/(1+g*r)
            series.append((w,h,torch.stack([D.amax(),(chi>1).double().mean(),chi.amax(),w.abs().max(),h.abs().max(),r.mean(),tau.mean()])))
    r=(y-(K@w).abs()).square().mean(1,keepdim=True)
    m=Q@w
    sd=(sr*r+1e-6).sqrt()
    raw=gain*(sd*math.sqrt(2/math.pi)*torch.exp(-.5*(m/sd).square())+m*torch.erf(m/(math.sqrt(2)*sd)))+model.phi[6]
    weights=torch.softmax(-temp*(r/r.amin(-1,keepdim=True).clamp_min(1e-12)-1),-1)
    if how=='read':weights=weights.detach()
    return (weights*raw).sum(-1),series

def paircheck():
    K=torch.tensor([[1.,0.],[1.,0.],[0.,1.]],dtype=torch.double)
    dh=torch.tensor([1.,-1.,0.],dtype=torch.double)
    def cell(h):
        a=-h
        s=(a+2*torch.tanh(2*a/.3))/3
        hp=.8*(s-a)
        w=torch.linalg.solve(K.T@K+10*torch.eye(2),K.T@(s+hp))
        return torch.cat([w,hp])
    _,d=torch.autograd.functional.jvp(cell,torch.zeros_like(dh),dh)
    expected=.8*(1-1/3-4/.9)
    assert (d[:2].abs().max()<1e-12 and (d[2:]-expected*dh).abs().max()<1e-12)
    return d.tolist()

def diagnose(C,root):
    tr=prior(C)
    B,X=training(C)
    root.mkdir(parents=True,exist_ok=False)
    write(root/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['DIAGNOSTIC.md','MATH.md','common.py','diag.py']},prior=sha(tr/'manifest.json')))
    write(root/'pair.json',paircheck())
    streams=old.gen(1218201,128)
    for i in range(2):
        sp,y,Y=unpack(X,B,128,streams)
        for seed in S:
            for init in ['flat','pulse']:
                for keep in (1,0):
                    mode=['Reset','Full'][keep]
                    name=f'{seed}_{mode}_{init}_096.pt'
                    model=checkpoint(tr/name)
                    orig=model(sp,y,keep)
                    loss(orig,Y).mean().backward()
                    vg=vec(model)
                    for how in ['native','history','branch','stat','read',1.25,1.5,2.0,'warm']:
                        model.zero_grad(set_to_none=True)
                        out,states=probe(model,sp,y,keep,how)
                        obj=loss(out,Y).mean()
                        obj.backward()
                        v=vec(model)
                        if how in ['native','history','branch','stat','read']:
                            assert torch.equal(out,orig)
                        if how=='native':assert torch.equal(v,vg)
                        seq=[diag.tolist()+[w.grad.norm().item(),h.grad.norm().item()] for w,h,diag in states]
                        with (root/'trace.jsonl').open('a') as f:
                            print(json.dumps(dict(batch=i,seed=seed,init=init,mode=mode,how=str(how),
                                nmse=obj.item(),grad=v.norm().item(),seq=seq),allow_nan=False),file=f)
                    print(i,name,flush=True)
    seal(root)
if __name__=='__main__':diagnose(*map(Path,sys.argv[1:]))
