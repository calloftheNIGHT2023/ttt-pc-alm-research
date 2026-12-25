from common import *
def cap(s,a,r,power,choice):
    ratio=r/power
    k0=float(choice[1:])
    if choice[0]=='g':
        k=k0+(8-k0)*((ratio-.35)/.4).clamp(0.,1.)
    else:
        k=(8*ratio).clamp_min(k0)
    lim=k*a.abs()
    return torch.clamp(s,min=-lim,max=lim)
def unroll(m,sp,y,keep,choice,trace=False):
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
        if choice!='native':s=cap(s,a,r,power,choice)
        h=(h*keep+s-z)/(1+g*r)
        w=(K.mT@(s+h)+p*w)/(L+p+beta)
    r=(y-(K@w).abs()).square().mean(1,keepdim=True)
    mq=Q@w
    sd=(sr*r+1e-6).sqrt()
    raw=gain*(sd*math.sqrt(2/math.pi)*torch.exp(-.5*(mq/sd).square())+mq*torch.erf(mq/(math.sqrt(2)*sd)))+m.phi[6]
    weights=torch.softmax(-temp*(r/r.amin(-1,keepdim=True).clamp_min(1e-12)-1),-1)
    pred=(weights*raw).sum(-1)
    if trace:return pred,raw,r[:,0],weights[:,0]
    return pred
def screen(C,root):
    root.mkdir(exist_ok=False)
    tr=prior(C)
    verify(root.parent/'diagnostic')
    write(root/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['GATE.md','gate.py','common.py']}))
    B,X=training(C)
    streams=old.gen(1218201,128)
    opts=['g1.5','g2','r1.5','r2']
    results=[]
    for i in range(2):
        sp,y,Y=unpack(X,B,128,streams)
        for seed in S:
            for init in ['flat','pulse']:
                for keep in [1,0]:
                    name=['Reset','Full'][keep]
                    model=checkpoint(tr/f'{seed}_{name}_{init}_096.pt')
                    with torch.no_grad():assert torch.equal(model(sp,y,keep),unroll(model,sp,y,keep,'native'))
                    for k in opts:
                        model.zero_grad(set_to_none=True)
                        out,_,rss,_=unroll(model,sp,y,keep,k,True)
                        obj=loss(out,Y).mean()
                        obj.backward()
                        results.append(dict(batch=i,seed=seed,init=init,keep=keep,option=k,nmse=obj.item(),grad=vec(model).norm().item(),rss=rss.detach().mean().item()))
    write(root/'records.json',results)
    scores={}
    for k in opts:
        tab=[np.array([[u['nmse'],u['grad']] for u in results if u['option']==k and u['keep']==keep and u['init']==init]) for keep in [1,0] for init in ['flat','pulse']]
        med=np.stack([np.median(u,0) for u in tab])
        scores[k]=[int(not (med[:2,0].max()<.9 and med[:2,1].max()<1)),med[:2,0].max(),max(t[:,1].max() for t in tab[:2])]
        print(k,med.tolist(),scores[k],flush=True)
    winner=min(opts,key=lambda v:scores[v])
    write(root/'lock.json',dict(utc=now(),winner=winner,scores=scores))
    seal(root)
    print(winner)
if __name__=='__main__':screen(*map(Path,sys.argv[1:]))
