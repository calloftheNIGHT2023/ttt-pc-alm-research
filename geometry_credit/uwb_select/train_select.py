from select_core import *
import time
def witness():
    u=np.array([[1,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,0,1]],float)
    t=.12;A=-u*np.arange(4,9)[:,None];r=t*np.array([1.,1.,2.,0.,0.])
    y=np.arange(4,9)+r
    def run(gated):
        w=np.zeros(3);h=np.zeros_like(A);path=[]
        for k in range(2 if gated else 8):
            z=w-h-A;dist=np.linalg.norm(z,axis=1);v=z/dist[:,None]
            x=(y-dist)[:,None]*v;d=x.mean(0);w+=d
            c=(x*(x.sum(0)-x)).sum(1)/4
            b=.5+c/(.04+np.sum(x*x,1)) if gated else np.full(5,.5)
            h=b[:,None]*x-.5*d;path.append(w.copy())
        return np.array(path)
    flat=run(False);alt=run(True)
    g=.5-.25*r*r/(.04+r*r)
    expect=2*t*(g[0]-g[2])/5
    assert abs(flat).max()<1e-10 and abs(alt[1,0]-expect)<1e-10 and 0<expect<t
    rng=np.random.default_rng(1222400)
    U=rng.normal(size=(100,5,3));U/=np.linalg.norm(U,axis=-1,keepdims=True)
    residual=rng.normal(size=(100,5));X=residual[:,:,None]*U;maxgap=0.
    for i in range(5):
        s=np.arange(5)!=i;nu=.17
        e=residual[:,s];q=(U[:,s]*X[:,i,None]).sum(-1)
        c=((X[:,s].mean(1))*X[:,i]).sum(1)
        true=(e**2-(e-nu*q)**2).mean(1)
        ref=2*nu*c-nu**2*(q*q).mean(1)
        maxgap=max(maxgap,float(abs(true-ref).max()))
        assert np.all(true>=2*nu*c-nu**2*residual[:,i]**2-1e-12)
    assert maxgap<1e-12
    return dict(t=t,move=alt[1,0],expected=expect,flatmax=float(abs(flat).max()),base=t*t,
                proper=(t-expect)**2,reversed=(t+expect)**2,quadratic_gap=maxgap)
def freeze():
    R.mkdir(exist_ok=True,parents=True)
    d=R/'freeze';d.mkdir()
    data=o.pathhash()
    assert len(set(data.values()))==19
    write(d/'record.json',dict(prior=prior(),source=source(),data=data,test=TEST,utc=now()))
    seal(d)
def pre():
    stage=guard()
    if not (R/'build').exists():build()
    a={k:v[:64] for k,v in np.load(o.R/'pre/train.npz').items()}
    checks={};args=inputs(a)
    for n in NEW:
        m=Gate(n)
        comp=o.init('SV' if n=='Tie' else 'SF')
        with torch.no_grad():
            gap=(m(*args)-output(comp,args)).abs().max().item()
            assert gap<1e-11,(n,gap)
            m.coeff[:]=torch.tensor([.13,-.09,.06],dtype=torch.float64)
        def loss():return (m(*args)-torch.from_numpy(a['label'])).square().mean()
        loss().backward()
        dif=[]
        for j in range(3):
            if (n=='Solo' and j==0) or (n=='Corr' and j!=0):continue
            i=int(m.coeff.grad[:,j].abs().argmax());g=float(m.coeff.grad[i,j])
            with torch.no_grad():
                old=m.coeff[i,j].item();m.coeff[i,j]=old+1.e-6;left=loss().item()
                m.coeff[i,j]=old-1.e-6;right=loss().item();m.coeff[i,j]=old
            fd=(left-right)/2.e-6
            assert abs(fd-g)<1.e-6 and abs(g)>1.e-12,(n,j,g,fd)
            dif.append([g,fd])
        checks[n]=dict(fd=dif,zero_gap=gap,replay=match(m,n,a))
    w=witness()
    d=R/'pre';d.mkdir()
    write(d/'checks.json',dict(freeze=stage,build=verify(R/'build'),checks=checks,witness=w))
    seal(d)
    print('pre',w,flush=True)
def fit(s,n,a):
    orig=n=='SF'
    m=o.init('SF') if orig else Gate(n)
    opt=torch.optim.Adam(m.parameters(),lr=.025)
    hist=[];tic=time.perf_counter()
    for ix in np.load(o.R/'pre'/f'{s}.npy'):
        opt.zero_grad(set_to_none=True)
        z=output(m,inputs(a,ix)) if orig else m(*inputs(a,ix))
        loss=(z-torch.from_numpy(a['label'][ix])).square().mean()
        loss.backward();m.ctrl.grad[:,1]=0.
        assert torch.isfinite(loss) and all(x.grad is None or x.grad.isfinite().all() for x in m.parameters())
        opt.step();hist.append(loss.item())
    sec=time.perf_counter()-tic
    assert not m.ctrl[:,1].any()
    if orig:
        expected=o.model(s,'SF').state_dict()
        assert all(torch.equal(x,expected[k]) for k,x in m.state_dict().items())
    else:torch.save(m.state_dict(),R/'train'/f'{s}_{n}.pt')
    print(s,n,round(sec,2),round(np.mean(hist[-20:]),6),flush=True)
    return dict(seconds=sec,loss=hist,replay=orig,weights={k:t.tolist() for k,t in m.state_dict().items()})
def train():
    guard();stage=verify(R/'pre')
    d=R/'train';d.mkdir()
    a=dict(np.load(o.R/'pre/train.npz'))
    hist={f'{s}_{n}':fit(s,n,a) for s in SEEDS for n in ['SF']+NEW}
    write(d/'history.json',dict(pre=stage,results=hist));seal(d)
if __name__=='__main__':
    freeze();pre();train()
