from common_ret import *
OUT=Path(os.environ['ODDS_ROOT'])
FACT=['Full','Observer','Reset','Direct','Linear','Weighted','ClosedRead','Closed','Kernel']
def source():
    return {n:sha(HERE/n) for n in ['odds.py','ODDS.md','odds_queue.py','retained.py','common_ret.py']}
def models(arm):
    verify(ROOT/'lock')
    sel=get(ROOT/'lock'/'selection.json')
    for k,h in sel['sha'].items():assert sha(HERE/k)==h
    ret={}
    for seed in SEEDS:
        item=sel['models'][f'{arm}_{seed}']
        path=ROOT/arm/item['file']
        assert sha(path)==item['sha']
        ret[seed]=ck(path).requires_grad_(False)
    return ret
def extract(m,sp,y,arm,check=False):
    K,Q,w,L=sp
    if arm=='Kernel':return {'original':m(sp,y,arm)}
    closed=arm in ['Closed','ClosedRead','Weighted']
    v=m.v
    b=y.mean(1,keepdim=True).unsqueeze(2)*v[5]
    if arm=='Closed':
        w=K.mT@(y.unsqueeze(2)-b)/(L+v[0].exp()*L.mean(1,keepdim=True))
        lin=v[6].exp()*(Q@w+b).squeeze(2)
        res=(y.unsqueeze(2)-b-K@w).squeeze(2)
        if check:torch.testing.assert_close(lin,m(sp,y,arm))
        return dict(original=lin,lin=lin,res=res)
    mode='Direct' if arm=='Linear' else arm
    pred,d=m(sp,y,mode,trace=True)
    lin=d['lin'].squeeze(-1)
    if arm=='Linear':pred=lin
    if check:torch.testing.assert_close(pred,m(sp,y,arm))
    res=(y.unsqueeze(2)-b-K@d['w'])@d['weights'].unsqueeze(2)
    a=dict(original=pred,lin=lin,res=res.squeeze(2))
    if arm not in ['Linear','Direct']:
        assert m.read[3].abs()>1e-6
        a['cred']=d['credit'].squeeze(2)/m.read[3]
        if check:
            projected=m.read[1]*y+m.read[2]*a['res']+m.read[3]*a['cred']
            torch.testing.assert_close(lin+(d['A']@projected.unsqueeze(-1)).squeeze(2),pred)
    return a
def predict(v,C,y,lin,u,zero=False):
    beta=0. if zero else v[3].clamp(-4,4)
    t=v[2].clamp(math.log(.1),math.log(64.)).exp()
    a=(t*C+beta*(y*u)[:,None]).exp()
    z=(a@(y>0).double().unsqueeze(-1)).squeeze(-1)
    r=(a@(y<0).double().unsqueeze(-1)).squeeze(-1)
    return v[0].exp()*lin+v[1].exp()*((z+1e-8).log()-(r+1e-8).log())+v[4]*y.mean(1,keepdim=True)
def variants(arm):
    if arm=='Kernel':return []
    return ['zero','res']+(['cred'] if arm not in ['Closed','Direct','Linear'] else [])
def train(arm):
    d=OUT/arm
    d.mkdir(parents=True,exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha=source(),base=sha(ROOT/'lock'/'selection.json')))
    F=features('train')
    learned={}
    for seed,m in models(arm).items():
        opt={};params={}
        g=streams(seed+100)
        for key in variants(arm):
            params[key]=torch.tensor([math.log(.5),0.,math.log(8),0.,0.],dtype=torch.double,requires_grad=True)
            opt[key]=torch.optim.Adam([params[key]],lr=.03)
        if arm=='Kernel':continue
        for j in range(96):
            (sp,y,Y),dig=batch(F,g)
            with torch.no_grad():
                values=extract(m,sp,y,arm,j==0)
                C=cos(sp[1],sp[0])
            for key,v in params.items():
                u=values[key] if key!='zero' else torch.zeros_like(y)
                opt[key].zero_grad(set_to_none=True)
                p=predict(v,C,y,values['lin'],u)
                obj=loss(p,Y)
                obj.backward()
                assert torch.isfinite(obj) and torch.isfinite(v.grad).all()
                if j==0:
                    with torch.no_grad():
                        ref=torch.exp(8*C)
                        pc=(((ref*((y>0).double()[:,None,:])).sum(2)+1e-8)/((ref*((y<0).double()[:,None,:])).sum(2)+1e-8)).log()
                        torch.testing.assert_close(p,.5*values['lin']+pc)
                        step=torch.eye(5,dtype=v.dtype)[3]*1.e-6
                        fd=(loss(predict(v+step,C,y,values['lin'],u),Y)-loss(predict(v-step,C,y,values['lin'],u),Y))/2.e-6
                        assert abs(fd-v.grad[3])<1.e-7
                with (d/'train.jsonl').open('a') as f:print(json.dumps(dict(seed=seed,j=j,key=key,dig=dig,obj=float(obj.detach()),grad=v.grad.tolist())),file=f)
                opt[key].step()
        for key,v in params.items():learned[f'{arm}_{seed}_{key}']=v.detach().tolist()
    write(d/'learned.json',learned)
    seal(d)
def lock():
    d=OUT/'lock'
    sel={};hashes={}
    for a in FACT:
        verify(OUT/a)
        assert get(OUT/a/'freeze.json')['sha']==source()
        sel.update(get(OUT/a/'learned.json'))
        hashes[a]=sha(OUT/a/'manifest.json')
    d.mkdir(exist_ok=False)
    write(d/'selection.json',dict(utc=now(),sha=source(),sources=hashes,models=sel))
    seal(d)
    d=OUT/'queries'
    d.mkdir(exist_ok=False)
    write(d/'open.json',dict(utc=now(),lock=sha(OUT/'lock'/'selection.json')))
    F=features('test')
    a=[]
    for t in [1218621,1218622]:
        g=streams(t)
        a.extend(task(F,g) for _ in range(16))
    ids,w,y,Y=[torch.cat(x) for x in zip(*a)]
    X=F['raw'][ids]
    X=X-X[:,:128].mean(1,keepdim=True)
    np.savez(d/'input.npz',K=X[:,:128].numpy(),Q=X[:,128:].numpy(),y=y.numpy(),W=w.numpy(),ids=ids.numpy())
    np.save(d/'answers.npy',Y.numpy())
    seal(d)
@torch.no_grad()
def test(arm):
    verify(OUT/'lock');verify(OUT/'queries')
    sel=get(OUT/'lock'/'selection.json')
    assert sel['sha']==source()
    d=OUT/('test_'+arm)
    d.mkdir(exist_ok=False)
    write(d/'input.json',dict(utc=now(),lock=sha(OUT/'lock'/'selection.json'),queries=sha(OUT/'queries'/'manifest.json')))
    with np.load(OUT/'queries'/'input.npz') as z:
        K,Q,W,t=[torch.from_numpy(z[k]) for k in ['K','Q','W','y']]
    store={};timing={}
    def put(k,v):store.setdefault(k,[]).append(v.numpy())
    for seed,m in models(arm).items():
        name=f'{arm}_{seed}'
        for i in range(0,len(K),8):
            s=slice(i,i+8)
            sp=old.k.spectral(K[s],Q[s],W[s])[:4]
            y=t[s]
            values=extract(m,sp,y,arm)
            put(name,values['original'])
            if arm=='Kernel':continue
            C=cos(sp[1],sp[0])
            for k in ['lin','res','cred']:
                if k in values:put('saved_'+name+'_'+k,values[k])
            for key in variants(arm):
                n=name+'_'+key
                v=torch.tensor(sel['models'][n],dtype=torch.double)
                u=values[key] if key!='zero' else torch.zeros_like(y)
                st=time.perf_counter()
                p=predict(v,C,y,values['lin'],u)
                timing.setdefault(n,[]).append(time.perf_counter()-st)
                put(n,p)
                if arm=='Full' and key=='cred':
                    put(name+'_nobeta',predict(v,C,y,values['lin'],u,True))
    assert all(np.isfinite(x).all() for x in store.values())
    np.savez(d/'pred.npz',**{k:np.concatenate(v) for k,v in store.items()})
    write(d/'timing.json',timing)
    seal(d)
if __name__=='__main__':{'train':train,'lock':lock,'test':test}[sys.argv[1]](*sys.argv[2:])
