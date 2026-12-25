from net import *
def main():
    data=check_prior()
    d=OUT/'pre';d.mkdir(parents=True,exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha=sources(),data=data))
    B=geometry()[1][:,[0,5]];G=B.T@B
    r=np.array([.22,.16]);s=np.array([[-1,-1],[-1,1],[1,-1],[1,1.]])
    p=np.exp((s@r-.5*((s@G)*s).sum(1))/.05);p=p/p.sum()
    u=p@s;witness=np.linalg.solve(G,r).tolist()
    assert (np.linalg.solve(G,r)>0).all() and r[1]+G[0,0]-G[0,1]>0 and r[0]+G[1,1]-G[0,1]>0 and u[1]<-.58
    C=(s-u).T@(p[:,None]*(s-u))
    assert np.linalg.norm(C@G-G@C)>1e-4
    K=np.array([[1.,-1.],[-1.,1.]])
    P=np.linalg.inv(np.eye(2)+4*K)
    np.testing.assert_allclose(P@np.ones(2),1)
    np.testing.assert_allclose(P@np.array([1,-1]),[1/9,-1/9])
    x=loadset(PRE/'data'/f'{SEEDS[0]}.npz')
    sp,y=fullsample(x,slice(0,3))
    B,G,L,V,m,w,d0,gr=sp
    err={};native={}
    for arm in ALL:
        a=Solver('pulse').double()
        pred,z=a(sp,arm,True)
        loss=bitloss(pred,y);loss.backward()
        with torch.no_grad():
            if arm in ['Full','Dynamic','Reset','Closed','MultiClosed']:
                baseline=Mix('pulse').double()(sp,arm)
                native[arm]=float(abs(z['mix']-baseline).max())
                assert native[arm]<1e-10
            neg=a((B,G,L,V,m,-w,-d0,-gr),arm)
            torch.testing.assert_close(pred+neg,torch.ones_like(pred),atol=1e-9,rtol=0.)
            torch.testing.assert_close(pred,a((B,G,L,V,m,w.flip(2),d0,gr),arm),atol=1e-9,rtol=0.)
            tests=[(a.hyper,0),(a.v,0)]
            if arm in ITER:tests+=[(a.table,(95,0)),(a.table,(3,3)),(a.gate,1)]
            if arm in ['Joint','Diag','DynJoint']:tests.append((a.hyper,1))
            if arm in ['Closed','MultiClosed']:tests.append((a.v,6))
            errors=[]
            for par,i in tests:
                ad=par.grad[i].item();val=par[i].item()
                par[i]=val+1e-6;hi=float(bitloss(a(sp,arm),y))
                par[i]=val-1e-6;lo=float(bitloss(a(sp,arm),y))
                par[i]=val
                errors.append(abs((hi-lo)/2e-6-ad))
            assert max(errors)<1.e-5,(arm,errors)
            err[arm]=max(errors)
    with torch.no_grad():
        a=Solver('flat').double()
        _,z=a(sp,'Joint',True)
        for other in SWAPS:
            _,u2=a(sp,other,True,path=z['path'])
            if other!='Reset':torch.testing.assert_close(z['p4'],u2['p4'],atol=1.e-12,rtol=0)
        w0=w;h=0.;I=torch.eye(9,dtype=w.dtype)
        for j,l in enumerate(z['path']):
            q=w0-h;t=m*torch.tanh(q/(.08+a.table[j,3].exp()))
            act=.25*q+.75*t
            raw=(act-q)/3
            rhs=B.T@d0+l*(act+raw)
            w0=torch.linalg.solve(G+I*l.transpose(1,2)[:,:,:,None],rhs.transpose(1,2).unsqueeze(3)).squeeze(3).transpose(1,2)
            h=z['P']@raw if j>=4 else raw
        direct=float(abs(torch.sigmoid(w0-a.v[5].sigmoid()*raw)-z['z100']).max())
        assert direct<1e-9
    write(d/'report.json',dict(utc=now(),u=u.tolist(),ridge=witness,grad=err,native=native,direct=direct))
    seal(d);print('PASS',max(err.values()),direct)
if __name__=='__main__':main()
