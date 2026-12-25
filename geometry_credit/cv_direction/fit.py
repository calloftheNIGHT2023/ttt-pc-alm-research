from data import *
from example import witness
def preflight():
    d=ROOT/'preflight'
    d.mkdir(parents=True,exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),code=frozen(),cache=sha(BACK/'features'/'manifest.json')))
    result={'witness':witness()}
    F=features('train')
    t=task(F,streams(SEEDS[0]))
    for geo in GEOS:
        sp,y,Y=spec(F,geo,t)
        with torch.no_grad():
            K,Q,w,L=sp
            m=Signed(steps=8).double()
            m.phi[2:5]=0.
            m.phi[3:5]=math.log(2.)
            o,rec=m(sp,y,'Full',trace=True)
            assert torch.allclose(o,m(sp,y,'Reset'),atol=1e-10)
            p=L.mean(1,keepdim=True)
            a=w
            for gamma in rec['path']:
                a=(K.mT@(y-y.mean(1,keepdim=True)).unsqueeze(2)+(p+gamma)*a)/(L+p*.1+p+gamma)
            err=(rec['w']-a).abs().max().item()
            assert err<1.e-7,err
            result[geo+'_degeneracy']=err
            m=Signed(steps=1).double()
            m.phi[1]=-100.
            m.phi[2:5]=0.
            m.phi[3:5]=math.log(2.)
            o=m(sp,y,'Full',path=[torch.zeros_like(p)])
            center=y.mean(1,keepdim=True)
            I=torch.eye(64,dtype=K.dtype)
            exact=Q@torch.linalg.solve(K.mT@K+p*m.phi[0].exp()*I,K.mT@(y-center).unsqueeze(2))
            gap=(o-center-exact[:,:,0]).abs().max().item()
            assert gap<1.e-7,gap
            result[geo+'_direct']=gap
        for arm in ARMS:
            m=Signed('pulse',steps=7).double()
            with torch.no_grad():
                m.table[:,1:]=.05
                a=m(sp,y,arm)
                b=m((K,Q,-w,L),-y,arm)
                assert (a+b).abs().max().item()<1e-11
            def obj():return loss(m(sp,y,arm),Y)
            obj().backward()
            for name,v,k in [('coefficient',m.phi,3),('controller',m.table,(0,1)),('memory',m.phi,2),('read',m.phi,6)]:
                with torch.no_grad():
                    base=v[k].item();ad=v.grad[k].item()
                    v[k]=base+1e-7
                    hi=obj().item()
                    v[k]=base-1e-7
                    lo=obj().item()
                    v[k]=base
                    fd=(hi-lo)/2.e-7
                    assert abs(ad-fd)<1.e-5,(name,ad,fd)
                    result[geo+arm+name]=[ad,fd]
    write(d/'checks.json',result)
    seal(d)
    print('pass',result['witness'])
def fit(geo,arm):
    verify(ROOT/'preflight')
    assert frozen()==get(ROOT/'preflight'/'freeze.json')['code']
    assert geo in GEOS and arm in ARMS
    F=features('train')
    d=ROOT/(geo+'_'+arm)
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),code=frozen(),geo=geo,arm=arm))
    failures=[]
    for seed in SEEDS:
        for init in ('flat','pulse'):
            st=streams(seed)
            m=Signed(init)
            opt=torch.optim.Adam(m.parameters(),lr=.02)
            start=time.perf_counter()
            for j in range(1,193):
                t=task(F,st)
                dig=hashlib.sha256()
                for x in t:dig.update(x.numpy().tobytes())
                sp,y,Y=spec(F,geo,t,True)
                tick=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                P=m(sp,y,arm)
                obj=loss(P,Y)
                obj.backward()
                grad=vec(m)
                norm=grad.norm().item()
                if not math.isfinite(norm) or not torch.isfinite(obj):
                    failures.append(dict(seed=seed,init=init,step=j,grad=str(norm),loss=str(obj.item())))
                    write(d/f'failure_{seed}_{init}.json',failures[-1])
                    break
                opt.step()
                row=dict(seed=seed,init=init,step=j,grad=norm,seconds=time.perf_counter()-tick,loss=obj.item(),acc=acc(P,Y).mean().item(),input_hash=dig.hexdigest(),
                         table=grad[:-8].norm().item(),phi=grad[-8:].tolist())
                with (d/'steps.jsonl').open('a') as f:print(json.dumps(row,allow_nan=False),file=f)
                if j%48==0:
                    torch.save(m.state_dict(),d/f'{seed}_{init}_{j:03}.pt')
                    print(seed,init,j,round(time.perf_counter()-start,2),flush=True)
    write(d/'failures.json',failures)
    seal(d)
if __name__=='__main__':
    if len(sys.argv)==1:preflight()
    else:fit(sys.argv[1],sys.argv[2])
