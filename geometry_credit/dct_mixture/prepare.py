from model import *
def pre():
    out=OUT/'freeze'
    data=check_prior()
    out.mkdir(parents=True,exist_ok=False)
    write(out/'plan.json',dict(utc=now(),files=source(),data=data,prior=verify(PRE/'lock')))
    seal(out)
    d=OUT/'preflight';d.mkdir(exist_ok=False)
    out={}
    for arm in ['Full','Reset','Shared']:
        q=np.array([1.,-1.])
        for j in range(1,101):
            t=np.tanh(2*q)
            h=.4*(t-q)
            q=.6*t-(0 if arm=='Reset' else h.mean() if arm=='Shared' and j>4 else h)
        out[arm]=q.tolist()
    assert abs(out['Full'][0])<1e-8 and out['Shared'][0]>.3 and abs(out['Shared'][0]-out['Reset'][0])<1e-9
    B=geometry()[1][:,[0,5]]
    M=np.linalg.inv(B.T@B+.2*np.eye(2))
    r=(B.T@B@np.array([1.5,-.05]))[:,None]
    q=np.tile([[1.],[-1.]],(1,32))
    for j in range(1,101):
        t=np.tanh(10*q);w=M@(r+.2*t)
        raw=.49*(t-q)
        q=w-(raw.mean(1,keepdims=True) if j>4 else raw)
        assert ((w[1]>0)==(j>=4)).all()
    x=loadset(PRE/'data'/f'{SEEDS[0]}.npz')
    sp,y=fullsample(x,slice(0,3))
    B,G,L,V,m,w,d0,slope=sp
    checks={}
    for arm in TRAIN+CLOSED:
        net=Mix('pulse').double()
        p,info=net(sp,arm,trace=True)
        obj=bitloss(p,y);obj.backward()
        with torch.no_grad():
            if arm in ['Full','Reset','Dynamic']+CLOSED:
                native=DCT('pulse').double()(sp,arm)
                torch.testing.assert_close(info['p100'],native,atol=1e-11,rtol=0.)
            p_inv=net((B,G,L,V,m,-w,-d0,-slope),arm)
            torch.testing.assert_close(p+p_inv,torch.ones_like(p),atol=1e-10,rtol=0.)
            p_perm=net((B,G,L,V,m,w.flip(2),d0,slope),arm)
            torch.testing.assert_close(p,p_perm,atol=1e-10,rtol=0.)
            tests=[(net.v,0),(net.v,1)]
            if arm in TRAIN:tests.extend([(net.table,(96,0)),(net.table,(2,3)),(net.table,(95,4)),(net.gate,0)])
            else:tests.append((net.v,6))
            errors=[]
            for a,i in tests:
                z=a[i].item();ad=a.grad[i].item()
                a[i]=z+1e-6;hi=bitloss(net(sp,arm),y).item()
                a[i]=z-1e-6;lo=bitloss(net(sp,arm),y).item()
                a[i]=z
                errors.append(abs(ad-(hi-lo)/2e-6))
            assert max(errors)<1e-5,(arm,errors)
            checks[arm]=errors
    with torch.no_grad():
        net=Mix('pulse').double()
        _,f=net(sp,'Full',trace=True)
        _,h=net(sp,'Shared',trace=True,path=f['path'])
        torch.testing.assert_close(f['p4'],h['p4'],rtol=0.,atol=0.)
        a=w;history=0.
        for j,lam in enumerate(f['path']):
            q=a-history;t=m*torch.tanh(q/(.08+net.table[j,3].exp()))
            gamma=.5*net.table[j,4].sigmoid()
            s=gamma*q+(1-gamma)*t
            raw=gamma/(1-gamma)*(history+s-a)
            rhs=B.T@d0+lam*(s+raw)
            a=torch.linalg.solve(G+lam.transpose(1,2)[:,:,:,None]*torch.eye(9,dtype=w.dtype),rhs.transpose(1,2).unsqueeze(-1)).squeeze(-1).transpose(1,2)
            history=raw if j<4 else raw.mean(2,keepdim=True)
            if j==4:torch.testing.assert_close((a-history).mean(2),(a-raw).mean(2))
        delta=float(abs(torch.sigmoid(a-net.v[5].sigmoid()*raw)-h['chain']).max())
        assert delta<1e-9,delta
    write(d/'summary.json',dict(utc=now(),scalar=out,errors=checks,direct=delta))
    seal(d);print('PASS',delta)
if __name__=='__main__':pre()
