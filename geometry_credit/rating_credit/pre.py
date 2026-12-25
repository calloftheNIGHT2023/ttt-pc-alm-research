from nets import *
import itertools
def check():
    checks={}
    # Work posterior and the conditional prediction, enumerating four signs.
    v=np.array(list(itertools.product([-1.,1.],repeat=2)))
    xx=np.diag([1.,3.]);yy=np.array([.55,3.]);query=np.array([1.,-.26])
    def exact(noise):
        p=np.exp(-.5*((v@xx.T-yy)**2).sum(1)/noise)
        return float(p@v@query/p.sum())
    q=np.ones(2);us=[]
    for _ in range(4):
        t=np.tanh(q/.04)
        q=np.linalg.solve(xx.T@xx+.01*np.eye(2),xx.T@yy+.01*t)-.49*(t-q)
        us.append(q.tolist())
    assert abs(exact(3)+.07740767055678)<1.e-10 and exact(3)**2>.00599
    assert (q@query-exact(3))**2<.000035 and abs(exact(.05)-.74)<.00001
    checks['witness']=dict(path=us,query=q@query,bayes=exact(3),risk=(q@query-exact(3))**2,counter=exact(.05))
    a=first();x,y,w=inp(a)
    A=geom(x,y);g=A[2];f=A[3]
    m=model('PC')
    with torch.no_grad():
        m.tab[:,1:3]=torch.linspace(-.05,.05,16).reshape(8,2)
        p,path,stat=m(A,w,trace=True)
        pl=m(A,w,force='Local',path=path)
        assert torch.equal(p[0],pl[0])
        state=w.double();h=torch.zeros_like(state);fresh=[]
        X=x.double()
        prev=1.
        solve_error=0.
        for k,(b,r,s,temp,c,d) in enumerate(m.tab.double()):
            z=(1-state.abs()).square().mean(-1,keepdim=True)+.05
            l=(b+r*z.log()+s*(z/prev).log()).clamp(-5,4).exp()
            prev=z
            gamma=.5*c.sigmoid()
            center=state-h
            act=gamma*center+(1-gamma)*(center/temp.exp()).tanh()
            h=gamma/(1-gamma)*(h+act-state)
            rhs=(y.double()[:,None]@X)+l*(act+h)
            state=torch.linalg.solve((X.mT@X)[:,None]+l[...,None]*torch.eye(D,dtype=torch.double),rhs[...,None]).squeeze(-1)
            solve_error=max(solve_error,(state-kernel(g,f,A[5],A[4],l.float(),(act+h).float())).abs().max().item())
            if k+1 in K:
                z=state-h
                probs=(-.5*(z@X.mT-y.double()[:,None]).square().sum(-1)).softmax(1)
                fresh.append((probs[...,None]*z).sum(1))
        err=(p[:,:,1:]-torch.stack(fresh)).abs().max().item()
        assert max(solve_error,err)<1.e-4,(solve_error,err)
        checks.update(solve_error=solve_error,explicit_vs_pc=err,first_step_equal=True)
    # Formula includes current read correction even after cutting the history.
    M=.7*torch.linalg.inv(g[0].double()+.7*torch.eye(D,dtype=torch.double))
    a1=torch.linspace(-1,1,D,dtype=torch.double);a2=a1+.13
    t1,t2=a1.tanh(),a2.tanh()
    slope=torch.diag((t2-t1)/(a2-a1))
    op=lambda a:M@a.tanh()-.25*(a.tanh()-a)
    gap=(op(a2)-op(a1)-(M@slope+.25*(torch.eye(D)-slope))@(a2-a1)).abs().max().item()
    assert gap<1.e-12
    checks['secant_error']=gap
    # BP on a chain of 3, compared with complete summation.
    j=np.array([[0,.32,0],[.32,0,-.42],[0,-.42,0]])
    hh=np.array([.7,-.2,.1]);v=np.array(list(itertools.product([-1.,1.],repeat=3)))
    prob=np.exp(v@hh+.5*((v@j)*v).sum(1))
    msg=torch.zeros((1,1,3,3),dtype=torch.double)
    for _ in range(3):msg=bpstep(msg,torch.tensor(hh)[None,None],torch.tensor(j)[None,None])
    gap=abs(np.tanh(hh+msg.sum(2).numpy().ravel())-prob@v/prob.sum()).max()
    assert gap<1.e-10
    checks['tree_vs_enum']=gap
    grads={}
    for key in LEARN:
        m=model(key).double()
        aa=geom(x[:3].double(),y[:3].double())
        def score():
            val=apply(m(aa,w[:3].double()),ten(a['z'][:3]).double(),ten(a['base'][:3]).double())
            return (val-ten(a['label'][:3]).double()).square().mean()
        s=score()
        s.backward()
        par=m.loglam if hasattr(m,'loglam') else m.tab
        z=par.grad.flatten().abs().argmax().item()
        grad=par.grad.flatten()[z].item()
        with torch.no_grad():
            q=par.view(-1);v0=q[z].item()
            q[z]=v0+1e-5
            pos=score().item()
            q[z]=v0-1e-5
            fd=(pos-score().item())/2e-5
        assert abs(fd-grad)<1.e-6 and abs(grad)>1.e-10,(key,fd,grad)
        grads[key]=[grad,fd]
    checks['backprop_and_finite_difference']=grads
    return checks
if __name__=='__main__':
    if not (R/'input').exists():prepare()
    verify(R/'input')
    checks=check()
    print(checks)
    d=R/'pre';d.mkdir()
    write(d/'checks.json',checks)
    write(d/'freeze.json',dict(utc=now(),source=source(),input=verify(R/'input'),archive=sha(Z)))
    seal(d)
