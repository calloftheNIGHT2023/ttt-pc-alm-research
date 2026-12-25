from common import *
from gate import unroll
from anchored import anchored
def measure(m,sp,y,Y,keep,choice):
    m.zero_grad(set_to_none=True)
    truth=anchored(m,sp,y,keep) if choice=='anchor' else unroll(m,sp,y,keep,choice)
    loss(truth,Y).mean().backward()
    gt=vec(m)
    m.zero_grad(set_to_none=True)
    K,Q,w,L=sp
    mu,c,g,prox,sr,gain,_,temp=m.phi.exp().unbind()
    scale=L.mean(1,keepdim=True)
    p=scale*prox
    y=y.unsqueeze(-1)
    power=y.square().mean(1,keepdim=True)+1e-6
    prev=power
    h=0.
    states=[]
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
        tau=c*r+1e-6
        prob=torch.sigmoid(delta/tau)
        act=prob*pos+(1-prob)*neg
        k=(8*(r/power)).clamp_min(2.)
        lim=k*a.abs()
        s=torch.clamp(act,min=-lim,max=lim) if choice!='native' else act
        h=(h*keep+s-z)/(1+g*r)
        pp=p+(beta-mu)*1 if choice=='anchor' else p
        w=(K.mT@(s+h)+pp*w)/(L+p+beta)
        w.retain_grad()
        h.retain_grad()
        with torch.no_grad():
            D=(prob*(a>=-2*y)+(1-prob)*(a<=2*y))/3+prob*(1-prob)*(pos-neg).square()/tau
            clipped=(act.abs()>lim)&(choice!='native')
            D=torch.where(clipped,k,D)
            chi=keep*(1-D).abs()/(1+g*r)
            states.append((w,h,[r.mean().item(),D.max().item(),clipped.double().mean().item(),(chi>1).double().mean().item(),chi.max().item()]))
    r=(y-(K@w).abs()).square().mean(1,keepdim=True)
    mq=Q@w
    sd=(sr*r+1e-6).sqrt()
    raw=gain*(sd*math.sqrt(2/math.pi)*torch.exp(-.5*(mq/sd).square())+mq*torch.erf(mq/(math.sqrt(2)*sd)))+m.phi[6]
    weights=torch.softmax(-temp*(r/r.amin(-1,keepdim=True).clamp_min(1e-12)-1),-1)
    pred=(weights*raw).sum(-1)
    z=loss(pred,Y).mean()
    z.backward()
    assert torch.equal(truth,pred) and torch.equal(gt,vec(m))
    series=[v+[w.grad.norm().item(),h.grad.norm().item()] for w,h,v in states]
    return dict(nmse=z.item(),grad=gt.norm().item(),early=m.table.grad[:10].norm().item(),
        late=m.table.grad[-10:].norm().item(),seq=series)
def run(C,root):
    src=root/'validation'
    verify(src)
    verify(root/'train')
    hist=prior(C)
    lock=get(src/'lock.json')
    d=root/'replay'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['REPLAY.md','replay.py']},lock=sha(src/'lock.json')))
    B,X=training(C)
    streams=old.gen(1218201,128)
    for i in range(2):
        sp,y,Y=unpack(X,B,128,streams)
        for key,v in lock['models'].items():
            native='_native_' in key
            anchor='_anchor_' in key
            ck=(hist if native else (root/('anchor'+key[:7]) if anchor else root/'train'))/v['file']
            assert sha(ck)==v['sha']
            m=checkpoint(ck)
            keep=int(key.endswith('Full'))
            row=measure(m,sp,y,Y,keep,'native' if native else ('anchor' if anchor else 'r2'))
            if anchor or '_free_' in key:
                for center in (0,1):
                    histo=[]
                    m.zero_grad(set_to_none=True)
                    obj=loss(anchored(m,sp,y,keep,inspect=histo,anchor=bool(center)),Y).mean()
                    obj.backward()
                    row['center'+str(center)]=dict(trace=histo,grad=vec(m).norm().item(),nmse=obj.item())
            with (d/'trace.jsonl').open('a') as f:print(json.dumps(dict(key=key,batch=i,**row),allow_nan=False),file=f)
    # Include fixed pulse snapshots even if validation selects flat.
    streams=old.gen(1218201,128)
    for i in range(2):
        sp,y,Y=unpack(X,B,128,streams)
        for seed in S:
            for init in ('flat','pulse'):
                for arm in ('free','anchor'):
                    for method in ('Full','Reset'):
                        name=f'{seed}_{arm}_{method}_{init}_096.pt'
                        folder=root/'train' if arm=='free' else root/f'anchor{seed}'
                        if not (folder/name).exists():continue
                        m=checkpoint(folder/name)
                        for center in (0,1):
                            histo=[]
                            with torch.no_grad():
                                p=anchored(m,sp,y,int(method=='Full'),inspect=histo,anchor=bool(center))
                            with (d/'centers.jsonl').open('a') as f:print(json.dumps(dict(ckpt=name,batch=i,center=center,trace=histo,nmse=loss(p,Y).mean().item()),allow_nan=False),file=f)
    seal(d)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
