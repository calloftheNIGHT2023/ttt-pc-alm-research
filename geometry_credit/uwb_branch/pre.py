from solver import *
def checks():
    # Witness. A fourth support is sufficient here.
    ang=np.arange(3)*2*np.pi/3
    a=np.vstack([[-.5,0,0],-4*np.c_[np.full(3,2/3),np.sqrt(5)/3*np.cos(ang),np.sqrt(5)/3*np.sin(ang)]])
    x=np.array([-3.,0,0])
    r=np.linalg.norm(a-x,axis=1)
    assert np.linalg.matrix_rank(a[1:]-a[0])==3
    w=np.zeros(3);h=np.zeros_like(a);seq=[]
    for _ in range(2):
        z=w-h-a
        e=z*(r[:,None]/np.linalg.norm(z,axis=1,keepdims=True)-1)
        u=(w+.8*e.mean(0))/1.25
        h=.7*(w-u+.8*e)
        seq.append(u.tolist());w=u
    assert np.linalg.norm(seq[0])<1e-12 and np.linalg.norm(w+[.8,0,0])<1e-12
    check=dict(witness=seq,global_mse=9.,local_mse=(4.-np.linalg.norm(w-[1,0,0]))**2)
    tr=dict(np.load(R/'input'/'train.npz'))
    ix=np.load(R/'input'/f'{SEEDS[0]}.npy')[0]
    A,y,Q=inputs(tr,ix)
    init,n,h2=start(A,y)
    point=init[:,0]
    truth=norm(A-point[:,None]).squeeze(-1)
    o,g,f=algebra(A,truth)
    err=abs(o+torch.linalg.solve(g,f.mT).mT-point[:,None]).max()
    assert err<1e-8,err
    check['closed_noiseless']=err.item()
    pc=Solver('PC')
    with torch.no_grad():
        pc.ctrl[:,1]=torch.linspace(-.2,.3,8)
        pc.ctrl[:,2]=torch.linspace(.9,1.8,8)
        (pred,_),path,traj,pr=pc(A,y,Q,trace=True)
        (copy,_),path2,t2,_=pc(A,y,Q,trace=True,force='Vector')
        gap=(traj-t2).abs().max().item()
        assert gap<1e-11
        check['vector_max']=gap
        assert torch.equal(pc(A,y,Q,force='Cut',path=path)[0][0],pred[0])
        Q2=Q+1.
        (_,loc),_,tr2,pr2=pc(A,y,Q2,trace=True)
        assert torch.equal(traj,tr2) and torch.equal(pr,pr2)
        check['query_does_not_change_state']=True
        # Recompute explicit primal activity and common normal equation.
        w=init.numpy().copy();h=np.zeros((len(A),8,5,3))
        worst=0.
        for k in range(8):
            beta=float(pc.ctrl[k,2].sigmoid());alpha=float(pc.ctrl[k,3].sigmoid())
            lam=path[k].numpy()
            q=w[:,:,None]-h;t=q-A.numpy()[:,None]
            unitvec=t/np.linalg.norm(t,axis=-1,keepdims=True)
            act=A.numpy()[:,None]+(beta*y.numpy()[:,None,:,None]+(1-beta)*np.linalg.norm(t,axis=-1,keepdims=True))*unitvec
            w=((act+h).sum(2)+5*lam*init.numpy())/(5*(1+lam))
            h=alpha*(h+act-w[:,:,None])
            worst=max(worst,abs(w-traj[k].numpy()).max())
        assert worst<1e-10
        check['explicit']=worst
    grads={}
    for arm in LEARN:
        m=Solver(arm)
        def objective():return (m(A,y,Q)[0]-torch.as_tensor(tr['label'][ix])).square().mean()
        loss=objective();loss.backward()
        p=getattr(m,'ctrl',getattr(m,'lam',m.temps))
        j=p.grad.abs().flatten().argmax().item()
        deriv=p.grad.flatten()[j].item()
        with torch.no_grad():
            z=p.flatten();c=z[j].item()
            z[j]=c+1e-5;pos=objective().item()
            z[j]=c-1e-5;fd=(pos-objective().item())/2e-5
        assert abs(deriv-fd)<1e-6 and abs(deriv)>1e-10,(arm,fd,deriv)
        grads[arm]=[deriv,fd]
    check['finite_differences']=grads
    return check
if __name__=='__main__':
    if not (R/'input'/'manifest.json').exists():prepare()
    verify(R/'input')
    rec=checks();print(rec)
    d=R/'pre';d.mkdir()
    write(d/'freeze.json',dict(source=src(),data=verify(R/'input'),utc=now()))
    write(d/'checks.json',rec)
    seal(d)
