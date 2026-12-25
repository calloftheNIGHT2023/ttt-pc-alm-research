"""Frozen three-parameter supervised control. Evaluation labels not accessed."""
from data import *
def init():
    return torch.tensor([math.log(.1),1.,0.],requires_grad=True)
def predict(v,sp,y):
    K,Q,_,L=sp
    mu=L.mean(1,keepdim=True)*v[0].exp()
    b=y.mean(1,keepdim=True)
    return v[2].exp()*((Q@((K.mT@(y-b).unsqueeze(2))/(L+mu))).squeeze(2)+b*v[1])
def preflight(F):
    t=task(F,streams(SEEDS[0]))
    result={}
    for geo in GEOS:
        sp,y,Y=spec(F,geo,t)
        x=F[geo][t[0]]
        x=x-x[:,:128].mean(1,keepdim=True)
        K,Q=x[:,:128],x[:,128:]
        G=K.mT@K
        v=init().detach().double().requires_grad_()
        out=predict(v,sp,y)
        g=torch.autograd.grad(loss(out,Y),v)[0]
        with torch.no_grad():
            mu=G.diagonal(dim1=1,dim2=2).mean(1)[:,None,None]*v[0].exp()
            b=y.mean(1,keepdim=True)
            u=torch.linalg.solve(G+mu*torch.eye(64),K.mT@(y-b).unsqueeze(2))
            err=(out-(Q@u).squeeze(2)-b).abs().max().item()
            assert err<1.e-10
            fd=[]
            for j in range(3):
                h=torch.eye(3,dtype=v.dtype)[j]*1.e-6
                fd.append(((loss(predict(v+h,sp,y),Y)-loss(predict(v-h,sp,y),Y))/2.e-6).item())
            np.testing.assert_allclose(fd,g.numpy(),atol=1e-8)
            result[geo]=dict(direct=err,fd=fd,grad=g.tolist())
    return result
def fit():
    d=ROOT/'learned_closed'
    d.mkdir(exist_ok=False)
    meta=get(ROOT/'lock'/'lock.json')
    for k,v in meta['code'].items():assert sha(HERE/k)==v
    write(d/'freeze.json',dict(utc=now(),lock=sha(ROOT/'lock'/'lock.json'),sha={k:sha(HERE/k) for k in ['CLOSED_CONTROL.md','closed_control.py']}))
    F=features('train')
    write(d/'checks.json',preflight(F))
    V=features('valid')
    best={};params={};scores={}
    for geo in GEOS:
        verify(ROOT/(geo+'_Full'))
        hist=[json.loads(t) for t in (ROOT/(geo+'_Full')/'steps.jsonl').read_bytes().splitlines()]
        matched={(a['seed'],a['step']):a['input_hash'] for a in hist}
        vs=streams(1218411)
        val=[spec(V,geo,task(V,vs)) for _ in range(12)]
        for seed in SEEDS:
            key=f'{geo}_{seed}'
            v=init()
            opt=torch.optim.Adam([v],lr=.02)
            g=streams(seed)
            choose={}
            for j in range(1,193):
                t=task(F,g)
                h=hashlib.sha256()
                for a in t:h.update(a.numpy().tobytes())
                assert matched[seed,j]==h.hexdigest()
                sp,y,Y=spec(F,geo,t,True)
                tick=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                obj=loss(predict(v,sp,y),Y)
                obj.backward()
                assert torch.isfinite(v.grad).all() and torch.isfinite(obj)
                opt.step()
                elapsed=time.perf_counter()-tick
                with (d/'steps.jsonl').open('a') as f:print(json.dumps(dict(key=key,step=j,input_hash=h.hexdigest(),loss=obj.item(),seconds=elapsed,grad=v.grad.tolist())),file=f)
                if j%48==0:
                    with torch.no_grad():
                        name=key+'_'+str(j)
                        param=v.double()
                        p=torch.cat([predict(param,sp,y) for sp,y,Y in val])
                        T=torch.cat([Y for sp,y,Y in val])
                        sc=torch.stack([acc(p,T),torch.nn.functional.softplus(-T*p).mean(1)],1).numpy()
                        params[name]=param.tolist();scores[name]=sc
                        choose[name]=sc.mean(0)
            best[key]=min(choose,key=lambda n:(-choose[n][0],choose[n][1]))
            print(best[key],choose[best[key]],flush=True)
    np.savez(d/'val.npz',**scores)
    write(d/'selection.json',dict(utc=now(),best=best,params=params))
    seal(d)
def predict_test():
    d=ROOT/'learned_closed'
    verify(d)
    rec=get(d/'selection.json')
    dest=ROOT/'test_closed'
    dest.mkdir(exist_ok=False)
    write(dest/'open.json',dict(utc=now(),selection=sha(d/'selection.json')))
    pred={}
    for geo in GEOS:
        pr=ROOT/('test_'+geo)
        verify(pr)
        with np.load(pr/'pred.npz') as z:
            x,q,w,y=[torch.from_numpy(z[k]) for k in ['K','Q','W','y']]
            sp=old.k.spectral(x,q,w)[:4]
            for seed in SEEDS:
                key=f'{geo}_{seed}'
                v=torch.tensor(rec['params'][rec['best'][key]],dtype=x.dtype)
                pred[key]=predict(v,sp,y).numpy()
    np.savez(dest/'pred.npz',**pred)
    seal(dest)
if __name__=='__main__':
    fit()
    with torch.no_grad():predict_test()
