from solver_dct import *
def witness():
    B=geometry()[1][:,[0,5]]
    G=B.T@B
    r=G@np.array([1.5,-.05])
    assert r[1]-G[0,0]-G[0,1]<0 and r[1]>G[0,1]
    out=dict(G=G.tolist(),r=r.tolist(),r2_minus_C=r[1]-G[0,1],linear_coefficient=r[1]-G[0,0]-G[0,1])
    for keep in [0,1]:
        w=np.array([1.,-1.])[:,None]+np.linspace(-1e-4,1e-4,32)
        h=np.zeros_like(w)
        lam=.2
        seq=[]
        for j in range(100):
            a=w-keep*h
            t=np.sign(a)
            if j<7:seq.append(a[:,0].tolist())
            s=(a+t)/2
            hh=(keep*h+s-w)
            h=.5*(t-a)
            np.testing.assert_allclose(h,hh,atol=1e-14)
            np.testing.assert_allclose(s+h,t,atol=1e-14)
            w=np.linalg.solve(G+np.eye(2)*lam,r[:,None]+lam*t)
            assert (w[0]>0).all() and ((w[1]>0)==bool(keep and j>=3)).all()
        out[str(keep)]=seq
    return out
def pre():
    d=ROOT/'preflight'
    verify(ROOT/'data')
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),src=source(),data=sha(ROOT/'data'/'manifest.json')))
    x=loadset(ROOT/'data'/f'{SEEDS[0]}.npz')
    sp,y=fullsample(x,slice(0,4))
    B,G,L,V,m,w,d0,slope=sp
    report={'witness':witness(),'rank':int(torch.linalg.matrix_rank(G))}
    with torch.no_grad():
        model=DCT('pulse',7).double()
        p,info=model(sp,'Full',trace=True)
        h=0.;w0=w
        for j,lam in enumerate(info['path']):
            q=w0-h
            T=.08+model.table[j,3].exp()
            t=m*torch.tanh(q/T)
            a=.5*model.table[j,4].sigmoid()
            s=a*q+(1-a)*t
            h=(a/(1-a))*(h+s-w0)
            torch.testing.assert_close(s+h,t)
            rhs=B.T@d0+lam*(s+h)
            w0=torch.linalg.solve(G+lam.transpose(1,2)[:,:,:,None]*torch.eye(9,dtype=y.dtype),rhs.transpose(1,2).unsqueeze(-1)).squeeze(-1).transpose(1,2)
        report['native_error']=float(abs(w0-info['w']).max())
        assert report['native_error']<1e-10
        for a in ['Full','Reset','Dynamic']:
            mm=DCT(steps=1).double()
            mm.v[5]=-100.
            if a=='Full':ref=mm(sp,a)
            else:torch.testing.assert_close(mm(sp,a),ref,atol=1e-12,rtol=1e-12)
    for arm in ARMS:
        model=DCT('pulse',7).double()
        def obj():return bitloss(model(sp,arm),y)
        obj().backward()
        with torch.no_grad():
            neg=(B,G,L,V,m,-w,-d0,-slope)
            equiv=(model(sp,arm)+model(neg,arm)-1).abs().max().item()
            assert equiv<1.e-9
            checks=[]
            ls=[(model.v,0),(model.v,1)]
            if arm in ARMS[:4]:ls.extend([(model.table,(0,0)),(model.table,(2,3)),(model.table,(2,4))])
            if arm in ['Closed','MultiClosed']:ls.append((model.v,6))
            for a,j in ls:
                base=a[j].item();ad=a.grad[j].item()
                a[j]=base+1e-6
                hi=obj().item()
                a[j]=base-1e-6
                lo=obj().item()
                a[j]=base
                fd=(hi-lo)/2e-6
                assert abs(fd-ad)<1e-5,(arm,j,fd,ad)
                checks.append([ad,fd])
            report[arm]=dict(equiv=equiv,grad=checks)
    write(d/'checks.json',report)
    seal(d)
    print('pass',report['rank'],report['native_error'])
if __name__=='__main__':pre()
