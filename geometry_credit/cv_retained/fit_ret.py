from common_ret import *
def preflight():
    d=ROOT/'preflight'
    d.mkdir(parents=True,exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha=code(),cache=sha(BACK/'features'/'manifest.json')))
    F=features('train')
    (sp,y,Y),_=batch(F,streams(SEEDS[0]))
    sp=tuple(t[:2] for t in sp)
    y,Y=y[:2],Y[:2]
    K,Q,W,L=sp
    result={}
    with torch.no_grad():
        m=Head('pulse').double()
        oldm=Signed('pulse').double()
        m.read[1:4]=0.
        for arm,prior in [('Full','Full'),('Reset','Reset'),('Linear','Direct')]:
            diff=float((m(sp,y,arm)-oldm(sp,y,prior)).abs().max())
            assert diff<1e-10
            result[arm]=diff
        a=m(sp,y,'Closed')
        b=y.mean(1,keepdim=True)
        ref=Q@torch.linalg.solve(K.mT@K+torch.eye(64,dtype=K.dtype)*m.v[0].exp()*L.mean(1,keepdim=True),K.mT@(y-b).unsqueeze(2))
        torch.testing.assert_close(ref[:,:,0]+b,a,rtol=1e-10,atol=1e-10)
        torch.testing.assert_close(m(sp,y,'Weighted'),a,rtol=1e-10,atol=1e-10)
        m.read[3]=1.
        m.v[4]=m.v[3]
        _,info=m(sp,y,'Full',trace=True)
        assert info['orth'].abs().max()<1.e-10
        result['equal']=float(info['orth'].abs().max())
        rows=[[1,2]]*21+[[2,-4]]*21+[[3,2]]*21+[[1,0]]
        x=torch.tensor(rows,dtype=y.dtype)
        x=torch.cat([x,-x])[None]
        wy=x[:,:,0].sign()
        init=torch.tensor([[(2*j-31)/1600,(2*((13*j+5)%32)-31)/1600] for j in range(32)],dtype=y.dtype).T[None]
        probes=torch.cat([x,2*x],1)
        ss=old.k.spectral(x,probes,init)[:4]
        m=Head().double()
        m.v[:5]=torch.tensor([math.log(21/799),math.log(21/799),math.log(4),math.log(3),-math.log(9)],dtype=y.dtype)
        m.table[:,0]=-math.log(799.)
        z,info=m(ss,wy,'Full',trace=True)
        H=torch.cat([probes,torch.ones_like(probes[:,:,:1]),info['A']@design(x,wy)],2)
        res=z[0]-H[0]@torch.linalg.pinv(H[0])@z[0]
        U=info['orth'].norm().item()
        sub=H[0,:128]
        first=z[0,:128]-sub@torch.linalg.pinv(sub)@z[0,:128]
        result['witness']=[U,float(first.norm()),float(res.norm())]
        assert U>1e-6 and first.norm()<1e-8 and res.norm()>1e-6
    for arm in ARMS:
        m=Head('pulse').double()
        def obj():return loss(m(sp,y,arm),Y)
        obj().backward()
        with torch.no_grad():
            sign=(m((K,Q,-W,L),-y,arm)+m(sp,y,arm)).abs().max().item()
            assert sign<1e-9
            ls=[(m.v,0),(m.v,5)]
            if arm in DYN:ls+=[(m.table,(90,0))]
            if arm not in ['Linear','Closed']:ls+=[(m.read,0)]
            if arm in ['Full','Reset','Observer','ClosedRead','Weighted']:ls+=[(m.v,3),(m.read,3)]
            if arm=='Weighted':ls+=[(m.wgt,2)]
            if arm=='Kernel':ls+=[(m.mix,0)]
            checks=[]
            for vec,k in ls:
                center=vec[k].item()
                ad=vec.grad[k].item()
                vec[k]=center+1.e-6
                plus=obj().item()
                vec[k]=center-1.e-6
                minus=obj().item()
                vec[k]=center
                fd=(plus-minus)/2e-6
                assert abs(fd-ad)<1.e-5,(arm,k,fd,ad)
                checks.append([ad,fd])
            result['check_'+arm]=dict(gradient=checks,sign=sign)
    write(d/'checks.json',result)
    seal(d)
    print('preflight pass',result['witness'])
def fit(arm):
    verify(ROOT/'preflight')
    assert code()==get(ROOT/'preflight'/'freeze.json')['sha']
    d=ROOT/arm
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha=code(),arm=arm,active=active(arm)))
    F=features('train')
    failure=[]
    for seed in SEEDS:
        for init in initset(arm):
            g=streams(seed)
            m=Head(init)
            opt=torch.optim.Adam(m.parameters(),lr=.02)
            for j in range(1,193):
                (sp,y,Y),dig=batch(F,g,True)
                st=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                pred=m(sp,y,arm)
                obj=loss(pred,Y)
                obj.backward()
                norms={n:p.grad.norm().item() for n,p in m.named_parameters() if p.grad is not None}
                grad=math.hypot(*norms.values())
                if not math.isfinite(grad) or not torch.isfinite(obj):
                    failure.append(dict(seed=seed,init=init,step=j,grad=str(grad),loss=str(obj.item())))
                    write(d/'failures.json',failure)
                    raise ValueError(failure)
                opt.step()
                row=dict(seed=seed,init=init,step=j,grad=grad,norms=norms,seconds=time.perf_counter()-st,loss=obj.item(),input_hash=dig)
                with (d/'steps.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
                if j%48==0:
                    torch.save(m.state_dict(),d/f'{seed}_{init}_{j:03}.pt')
                    print(seed,init,j,obj.item(),flush=True)
    write(d/'failures.json',failure)
    seal(d)
if __name__=='__main__':
    if len(sys.argv)==1:preflight()
    else:fit(sys.argv[1])
