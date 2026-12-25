from base import *
from replay import measure
from gate import cap
def paired(m,sp,y):
    K,Q,w,L=sp
    y=y[:,:,None]
    power=prev=y.square().mean(1,keepdim=True)+1e-6
    mu,c,g,prox=m.phi[:4].exp().unbind()
    scale=L.mean(1,keepdim=True)
    h=0.
    for j in (0,1):
        b,d,f=m.table[j]
        z=K@w
        r=(z.abs()-y).square().mean(1,keepdim=True)
        beta=mu+scale*torch.exp((b+d*torch.log((r+1e-6)/power)+f*torch.log((r+1e-6)/prev)).clamp(-16,5))
        prev=r+1e-6
        def activity(keep):
            a=z-keep*h
            pos,neg=((2*y+a)/3).clamp_min(0),((-2*y+a)/3).clamp_max(0)
            E=lambda t:(t.abs()-y).square()+.5*(t-a).square()
            pi=torch.sigmoid((E(neg)-E(pos))/(c*r+1e-6))
            s=cap(pi*pos+(1-pi)*neg,a,r,power,'r2')
            hn=(s-a)/(1+g*r)
            w2=(K.mT@(s+hn)+(scale*prox+beta-mu)*w)/(L+scale*prox+beta)
            return s+hn,hn,w2
        t,hf,wf=activity(1)
        tr,hr,wr=activity(0)
        if j==0:
            assert torch.equal(wf,wr)
            w,h=wf,hf
        else:
            u=Q@((K.mT@(t-tr))/(L+scale*prox+beta))
            check=(u-Q@(wf-wr)).abs().max().item()
            assert check<1e-10
            return dict(step2_rms=u.square().mean().sqrt().item(),step2_err=check,
                       target_rms=(t-tr).square().mean().sqrt().item())
def probe():
    d=ROOT/'probe'
    d.mkdir(exist_ok=False)
    verify(ROOT/'validation')
    write(d/'freeze.json',dict(utc=now(),sha=code(['probe.py','PROBE.md','../cv_stability/replay.py']),lock=sha(ROOT/'validation'/'lock.json')))
    nets={'initial':Solver().double()}
    for key,info in get(ROOT/'validation'/'lock.json')['models'].items():
        if '_Full_' not in key:continue
        path=ROOT/key.rsplit('_',1)[0]/info['fn']
        assert sha(path)==info['sha']
        nets[key]=checkpoint(path)
    F=features('train')
    st=streams(1218300)
    rows=[]
    for i in range(2):
        bat=batch(F,st)
        for geo in GEOS:
            sp,y,Y=inputs(F,geo,bat)
            for name,m in nets.items():
                rec=measure(m,sp,y,Y,1,'anchor')
                with torch.no_grad():
                    a=anchored(m,sp,y,1,True)
                    b=anchored(m,sp,y,0,True)
                    vals=paired(m,sp,y)
                    for pre,j in [('weighted',0),('uniform',1)]:
                        P,R=(a[j],b[j]) if j==0 else (a[j].mean(2),b[j].mean(2))
                        diff=P-R
                        den=Y.var(1).clamp_min(1e-8)
                        align=(2*(Y-R)*diff).mean(1)/den
                        cost=diff.square().mean(1)/den
                        adv=loss(R,Y)-loss(P,Y)
                        assert torch.allclose(adv,align-cost,atol=1e-10)
                        vals[pre]=[float(x.mean()) for x in (align,cost,adv)]
                rows.append(dict(batch=i,key=name,geo=geo,**rec,**vals))
    write(d/'replay.json',rows)
    seal(d)
if __name__=='__main__':probe()
