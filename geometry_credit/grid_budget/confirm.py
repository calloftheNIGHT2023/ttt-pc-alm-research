from solver import *
from reference import direct,edge_bp
from score import measure
X=R/'confirm'
EXTRA=['LocalFit','LearnedBP']
class SumProduct(nn.Module):
    def __init__(self):
        super().__init__()
        self.c=nn.Parameter(torch.full((16,),float(np.log(J/(1-J)))))
        self.scale=nn.Parameter(torch.zeros(5))
        self.field=nn.Parameter(torch.zeros(()))
    def forward(self,y,w=None,arm=None):
        f=y*self.field.clamp(-3,3).exp()
        m=torch.zeros((4,*y.shape),dtype=y.dtype)
        z=[]
        for i,v in enumerate(self.c,1):
            a=torch.atanh(torch.tanh(torch.sigmoid(v))*torch.tanh((f+m.sum(0))[None]-m))
            pad=nn.functional.pad
            m=torch.stack([pad(a[1,:,:-1,:],(0,0,1,0)),pad(a[0,:,1:,:],(0,0,0,1)),
                           pad(a[3,:,:,:-1],(1,0)),pad(a[2,:,:,1:],(0,1))])
            if i in K:z.append(torch.sigmoid(2*self.scale[len(z)].clamp(-4,4).exp()*(f+m.sum(0))))
        return torch.stack(z)
def new(a):return SumProduct() if a=='LearnedBP' else Solver()
def check():
    assert setup()
    X.mkdir(exist_ok=False)
    write(X/'plan.json',dict(utc=now(),sha={k:sha(DIR/k) for k in ['confirm.py','CONFIRM.md']},parent=verify(R/'audit'),data=verify(R/'data')))
    with np.load(R/'data'/f'{TR[0]}.npz') as t:
        y=torch.tensor(t['y'][:3]);w=torch.tensor(t['w'][:3]);p=torch.tensor(t['P'][:3])
    bp=SumProduct().double()
    with torch.no_grad():bp.c.fill_(math.log(J/(1-J)))
    z=bp(y);loss(z,p).backward()
    err=float(abs(z.detach().numpy()-messages(y.numpy())).max())
    assert err<1e-10
    with torch.no_grad():
        ad=bp.c.grad[0].item()
        bp.c[0]+=1.e-5;hi=loss(bp(y),p)
        bp.c[0]-=2.e-5;lo=loss(bp(y),p)
        fd=abs(float((hi-lo)/2.e-5)-ad);assert fd<1e-6
        params=get(R/'pred'/'params.json')
        with np.load(R/'queries'/'input.npz') as t:Y,W=t['y'][:1],t['w'][:1]
        errors={}
        for arm in ARMS:
            for task,seed,key in jobs(arm):
                m=load(arm,key).double()
                out=m(torch.tensor(Y),torch.tensor(W),arm)
                ref=direct(Y[0],W[0],arm,params[key]['params'])[0]
                errors[key]=float(abs(ref-out.numpy()[:,0]).max())
        assert max(errors.values())<1e-10
    write(X/'checks.json',dict(bp=err,gradient=fd,errors=errors))
    print('PASS',err,fd,max(errors.values()),flush=True)
def fit():
    check()
    for arm in EXTRA:
        a='Local' if arm=='LocalFit' else arm
        d=X/arm;d.mkdir(exist_ok=False)
        for task,s,k in jobs(arm):
            net=new(arm).float()
            opt=torch.optim.Adam(net.parameters(),lr=.025)
            with np.load(R/'data'/f'{s}.npz') as v:x=dict(v)
            for j in range(64):
                sl=slice(j*16,j*16+16)
                y,w,z=[torch.tensor(x[n][sl],dtype=torch.float32) for n in ['y','w',task]]
                tick=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                val=loss(net(y,w,a),z);val.backward()
                norm=math.hypot(*(float(t.grad.norm()) for t in net.parameters() if t.grad is not None))
                assert math.isfinite(norm) and torch.isfinite(val)
                opt.step()
                tm=time.perf_counter()-tick
                with (d/'steps.jsonl').open('a') as f:
                    print(json.dumps(dict(key=k,j=j+1,batch=digest(x,sl),norm=norm,loss=val.item(),sec=tm)),file=f)
            torch.save(net.state_dict(),d/(k+'.pt'))
            print(k,flush=True)
        seal(d)
    write(X/'lock.json',dict(utc=now(),parents={a:verify(X/a if a in EXTRA else R/a) for a in ARMS+EXTRA}))
def query():
    d=X/'query';d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),lock=sha(X/'lock.json')))
    ids=np.random.default_rng(1218721).permutation(10000)[6656:7680]
    t=source_table('test');parts=[]
    for i in range(2):
        g=np.random.default_rng(1219011+i)
        g.integers(0,21,(256,2));g.standard_normal((256,N,N));g.choice([-1.,1.],(256,C,N,N))
        parts.append(samples(t,ids[512*i:512*(i+1)],g))
    np.savez(d/'input.npz',**{k:np.concatenate([x[k] for x,_ in parts]) for k in parts[0][0]})
    np.save(d/'answers.npy',np.concatenate([y for _,y in parts]))
    seal(d)
def bp_replay(y,m):
    f=y*np.exp(np.clip(float(m.field),-3,3))
    u=np.zeros((4,N,N))
    for c in m.c:
        temp=expit(float(c))
        q=f+u.sum(0)-u
        z=.5*(np.logaddexp(temp+q,-temp-q)-np.logaddexp(-temp+q,temp-q))
        u[0,1:]=z[1,:-1];u[1,:-1]=z[0,1:];u[2,:,1:]=z[3,:,:-1];u[3,:,:-1]=z[2,:,1:]
    return expit(2*np.exp(np.clip(float(m.scale[2]),-4,4))*(f+u.sum(0)))
@torch.no_grad()
def predict():
    with np.load(X/'query'/'input.npz') as t:
        Y=t['y'];W=t['w']
    dest=X/'pred';dest.mkdir(exist_ok=False)
    stats={};res={}
    for arm in ARMS+EXTRA:
        folder=X/arm if arm in EXTRA else R/arm
        assert verify(folder)==get(X/'lock.json')['parents'][arm]
        for task,seed,k in jobs(arm):
            m=new(arm)
            m.load_state_dict(torch.load(folder/(k+'.pt'),map_location='cpu',weights_only=True))
            m=m.double().eval()
            a='Local' if arm=='LocalFit' else arm
            if arm=='LearnedBP':m.c=nn.Parameter(m.c[:4].clone())
            else:m.table=nn.Parameter(m.table[:4].clone())
            def getval(y,w):
                if a in ['Closed','MultiClosed']:
                    f=y[:,None]*m.globals[0].clamp(-4,4).exp()
                    l=m.globals[1].clamp(-5,4).exp()
                    rhs=f+l*w if a=='MultiClosed' else f
                    V=m.V
                    q=V@((V.T@rhs@V)/(m.L+l))@V.T
                    u,v=m.read[2]
                    p=torch.sigmoid(u.clamp(-5,5).exp()*q)
                    if a=='Closed':return p[:,0]
                    z=2*p-1
                    s=((f*z).sum((2,3))+J*((z[:,:,1:]*z[:,:,:-1]).sum((2,3))+(z[:,:,:,1:]*z[:,:,:,:-1]).sum((2,3))))/N
                    return (p*(v.clamp(-5,4).exp()*s).softmax(1)[:,:,None,None]).sum(1)
                return m(y,w,a)[-1]
            y=torch.tensor(Y[:16]);w=torch.tensor(W[:16])
            getval(y,w);tt=[]
            for _ in range(11):
                tick=time.perf_counter();getval(y,w);tt.append(1e3*(time.perf_counter()-tick)/16)
            preds={k:[]}
            if a=='PC':preds|={f'{task}_To{v}_{seed}':[] for v in ['Local','Reset']}
            for i in range(0,len(Y),16):
                y=torch.tensor(Y[i:i+16]);w=torch.tensor(W[i:i+16])
                p=getval(y,w)
                preds[k].append(p.numpy())
                if a=='PC':
                    _,path=m(y,w,a,trace=True)
                    for v in ['Local','Reset']:preds[f'{task}_To{v}_{seed}'].append(m(y,w,v,path=path)[-1].numpy())
            vals={name:np.concatenate(data) for name,data in preds.items()}
            err=0.
            for i in [0,512]:
                if arm=='LearnedBP':check={k:bp_replay(Y[i],m)}
                else:
                    params={n:v.numpy().tolist() for n,v in m.named_parameters()}
                    p,path=direct(Y[i],W[i],a,params)
                    check={k:p[2]}
                    if a=='PC':
                        for v in ['Local','Reset']:check[f'{task}_To{v}_{seed}']=direct(Y[i],W[i],v,params,path)[0][2]
                err=max(err,max(float(abs(vals[n][i]-z).max()) for n,z in check.items()))
            assert err<1e-9,(k,err)
            stats[k]=dict(error=err,ms=tt)
            res.update(vals)
        print('checked',arm,flush=True)
    res['sumproduct']=messages(Y)[2]
    np.savez(dest/'all.npz',**res)
    write(dest/'info.json',dict(utc=now(),stats=stats,lock=sha(X/'lock.json'),input=sha(X/'query'/'input.npz')))
    seal(dest)
def score():
    h=verify(X/'pred')
    with np.load(X/'query'/'input.npz') as q:y=q['y']
    p=oracle(y);ref=oracle(y.transpose(0,2,1)).transpose(0,2,1)
    e=float(abs(p-ref).max());assert e<1e-10
    z=np.load(X/'query'/'answers.npy')
    with np.load(X/'pred'/'all.npz') as f:rows={k:measure(v[None],z,p)[0] for k,v in f.items()}
    rows['oracle']=measure(p[None],z,p)[0]
    g=np.random.default_rng(1219021)
    ix=np.hstack([g.integers(i,i+512,size=(5000,512),dtype=np.int32) for i in (0,512)])
    pairs={}
    for t in TASKS:
        for s in TR:
            for a in ARMS[1:]+EXTRA+['ToLocal','ToReset','oracle','sumproduct']:
                k=a if a in ['oracle','sumproduct'] else f'{t}_{a}_{s}'
                delta=rows[k]-rows[f'{t}_PC_{s}']
                for j in [0,1]:
                    v=delta[:,j]
                    pairs[f'{t}/{s}/{a}/{j}']=[float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist()]
    d=X/'audit';d.mkdir(exist_ok=False)
    np.savez_compressed(d/'rows.npz',**rows)
    np.save(d/'reference.npy',p)
    write(d/'summary.json',dict(parent=h,query=verify(X/'query'),utc=now(),err=e,
        means={k:v.mean(0).tolist() for k,v in rows.items()},pairs=pairs))
    seal(d);seal(X);print('PASS',verify(X))
if __name__=='__main__':
    fit();query();predict();score()
