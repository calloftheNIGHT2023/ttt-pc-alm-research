from solver import *
def calculus(seed):
    A,y,Q=inputs(dict(np.load(R/'input'/'train.npz')),0)
    A=A.numpy();Q=Q.numpy();x=A.mean(0)
    params=get(R/'train'/'hist.json')[f'PC_{seed}']['params']['ctrl']
    n=lambda z:np.linalg.norm(z,axis=-1)
    y=n(x-A)
    unit=(x-A)/y[:,None]
    sv,U=np.linalg.eigh(unit.T@unit/5)
    (l1,l2),(t1,t2),(a1,a2)=[[fn(row[i]) for row in params[:2]] for i,fn in [(0,np.exp),(2,lambda z:1/(1+np.exp(-z))),(3,lambda z:1/(1+np.exp(-z)))]]
    b1=t1/(1+l1);b2=t2/(1+l2)
    def step(w0,cut):
        w=w0;h=0.
        for l,b,a in [(l1,t1,a1),(l2,t2,a2)]:
            vec=w-h-A;de=(y/n(vec)-1)[:,None]*vec
            z=(w+b*de.mean(0)+l*w0)/(1+l)
            h=a*(w-z+b*de);w=z
            if cut:h=h.mean(0)
        return w
    vals=[]
    for s,u in zip(sv,U.T):
        dc=a1*t1*b2*s*(1-s)
        gc=1-(b1+t2)/(1+l2)*s+b2*(b1-a1*(t1-b1))*s*s
        gp=gc-dc
        eps=1e-5
        q=u@((x-Q)/n(x-Q)[:,None]).T
        theory=(gc**2-gp**2)*np.mean(q*q)
        gains=[]
        for cut,v in [(True,gc),(False,gp)]:
            wp,wm=[step(x+sign*u*eps,cut) for sign in [1,-1]]
            err=abs((wp-wm)/2/eps-v*u).max()
            assert err<1e-8,err
            gains.append(((n(wp-Q)-n(wm-Q))**2).mean()/(2*eps)**2)
        assert abs(gains[0]-gains[1]-theory)<1e-8
        vals.append(dict(s=s,Cut=gc,PC=gp,query_reduction=theory,numeric=gains[0]-gains[1]))
    return vals
@torch.no_grad()
def account(seed):
    data=dict(np.load(R/'contexts'/'support.npz'))
    x,y=map(torch.from_numpy,truth(data))
    A,Y,Q=inputs(data)
    pc=trained('PC',seed)
    initial=start(A,Y)[0]
    (p,_),l,w,wt=pc(A,Y,Q,trace=True)
    (cut,_),_,wc,at=pc(A,Y,Q,path=l,force='Cut',trace=True)
    for arm,v in [('PC',p),('Cut',cut)]:
        assert abs(v.numpy()-np.load(R/'pred'/f'{arm}_{seed}.npz')['p']).max()<1e-10
    def group(u):
        return float(torch.stack([u[data['code']==j].mean() for j in range(4)]).mean())
    dp=norm(w[3,:,:,None]-Q[:,None]).squeeze(-1)
    dc=norm(wc[3,:,:,None]-Q[:,None]).squeeze(-1)
    dist=((dp-dc)*(wt[2]+at[2])[:,:,None]*.5).sum(1)
    weight=((dp+dc)*(wt[2]-at[2])[:,:,None]*.5).sum(1)
    assert abs(dist+weight-(p[2]-cut[2])).max()<1e-10
    factor=2*y-p[2]-cut[2]
    u=unit(x[:,None]-A)
    S=(u.mT@u)/5
    eye=torch.eye(3,dtype=S.dtype)
    beta=pc.ctrl[:2,2].sigmoid()
    alpha=pc.ctrl[0,3].sigmoid()
    E,_=radial(initial[:,:,None],A,Y)
    h=alpha*((initial-w[0])[:,:,None]+beta[0]*E)
    hbar=h.mean(2,keepdim=True);d=h-hbar
    b2=beta[1]/(1+l[1])
    direction=w[0][:,:,None]-A[:,None]
    turn=(((direction-h)*(direction-hbar)).sum(-1)<0).any(2).any(1)
    approx=b2*((d*u[:,None]).sum(-1,keepdim=True)*u[:,None]).mean(2)
    e=initial-x[:,None]
    ideal=-b2*alpha*beta[0]*(e@(S@(eye-S)))
    actual=w[1]-wc[1]
    def metric(m,pred):
        # Average over eligible chains within each route, then give all four routes equal weight.
        def avg(z):
            return float(np.mean([z[m & torch.from_numpy(data['code']==j)[:,None]].mean().item() for j in range(4)]))
        cost=lambda v:avg((v*v).sum(-1))
        return dict(mass=group(m.double()),fraction=1-cost(actual-pred)/cost(actual),
                     cosine=avg((actual*pred).sum(-1))/(cost(actual)*cost(pred))**.5,rms=cost(actual)**.5)
    diag={}
    for key,mask in [('all',norm(e).squeeze(-1)>=0),('near',norm(e).squeeze(-1)<=.5),('far',norm(e).squeeze(-1)>.5)]:
        diag[key]=dict(observed=metric(mask,approx),ideal=metric(mask,ideal))
    return dict(calculus=calculus(seed),dist=group(factor*dist),weight=group(factor*weight),turn=group(turn.double()),check=diag,
                spectrum=[group(v) for v in torch.linalg.eigvalsh(S).unbind(-1)])
if __name__=='__main__':
    lock()
    rec=dict(analysis={str(s):account(s) for s in SEEDS},audit=verify(R/'audit'),script=sha(H/'account.py'),plan=sha(H/'SPECTRUM.md'))
    for s,u in rec['analysis'].items():print(s,u)
    d=R/'account'
    if d.exists():verify(d);assert get(d/'account.json')==rec
    else:d.mkdir();write(d/'account.json',rec);seal(d)
