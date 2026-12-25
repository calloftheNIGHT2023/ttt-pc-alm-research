from common_ret import *
OUT=Path(os.environ['JOINT_ROOT'])
PRIOR=Path(os.environ['ODDS_ROOT'])
LIST=['Full','Reset','Observer','Last','Direct','Weighted','Closed','Plain']
def src():return {k:sha(HERE/k) for k in ['joint.py','JOINT.md','joint_queue.py','common_ret.py','retained.py','odds.py']}
class Joint(Head):
    def __init__(self):
        super().__init__('pulse')
        self.beta=nn.Parameter(torch.tensor([math.log(.5),0.,math.log(8.),0.,0.]))
    def forward(self,sp,y,name,off=False,remove=False,trace=False):
        if name=='Plain':return super().forward(sp,y,'Closed')
        K,Q,w,L=sp
        v=self.v
        b=v[5]*y.mean(1,keepdim=True).unsqueeze(-1)
        yy=y.unsqueeze(2)
        mu=L.mean(1,keepdim=True)*v[0].exp()
        p=L.mean(1,keepdim=True)*v[1].exp()
        ell,lo,hi=v[2:5].sigmoid().unbind()
        if name=='Closed':
            w=K.mT@(yy-b)/(L+mu)
            lin=Q@w+b
            u=yy-b-K@w
        else:
            weighted=name=='Weighted'
            direct=name in ('Observer','Direct')
            if weighted:
                length=K.square().sum(2)
                align=(cos(K,K)@yy)*yy/8
                start=yy*(K@w.mean(2,keepdim=True)+b)
                c=self.wgt
                D=(c[0]*start+c[1]*(length/length.mean(1,keepdim=True)-1).unsqueeze(2)+c[2]*align).clamp(-4,4).exp()
                D=D/D.mean(1,keepdim=True)
                wc=torch.linalg.solve(K.mT@(K*D)+mu*torch.eye(64,dtype=y.dtype),K.mT@(D*(yy-b)))
                zc=K@wc+b
            prev=torch.ones_like(b)
            h=0.
            saved=[]
            for j in range(16 if weighted else 100):
                z=zc if weighted and j else K@w+b
                if not direct or (name=='Observer' and j<16):
                    a=z if name=='Reset' else z-h
                    corr=torch.where(yy*a<1,lo,hi)*(yy-a)
                    h=ell*corr
                    if j+1 in STEPS:saved.append(h*((1-ell*lo)/(ell*lo)))
                if weighted:continue
                r=(z-yy).square().mean(1,keepdim=True)+1.e-6
                l,d,f=self.table[j].unbind()
                logits=l+d*r.log()+f*(r/prev).log()
                prev=r
                eta=1.
                if direct:
                    logits=logits+self.ctrl[0]*torch.relu(1-yy*z).mean(1,keepdim=True)
                    eta=torch.sigmoid(self.ctrl[1]+self.ctrl[2]*(j/99))
                gamma=L.mean(1,keepdim=True)*logits.clamp(-16,5).exp()
                t=yy.expand_as(z) if direct or off else a+corr+h
                w=(K.mT@(t-b)+(p+eta*gamma)*w)/(L+mu+p+gamma)
            if weighted:w=wc.expand(-1,-1,32)
            res=yy-b-K@w
            weights=torch.softmax(-v[7].exp()*res.square().mean(1),dim=1)[:,:,None]
            lin=Q@(w@weights)+b
            u=res@weights if name in ('Direct','Last') else sum(pr*(h@weights) for pr,h in zip(self.read[4:].softmax(0),saved))
        a=self.beta
        t=a[2].clamp(math.log(.1),math.log(64.)).exp()
        bias=(0. if remove else a[3].clamp(-4,4))*yy*u
        logits=t*cos(Q,K)+bias.mT
        # log of sum(exp(scores)) + 1e-8, stable in single precision.
        def group(mask):
            x=logits.masked_fill(~mask[:,None],-1.e15)
            return torch.logsumexp(torch.cat([x,x.new_full((*x.shape[:2],1),math.log(1e-8))],2),2)
        odds=group(y>0)-group(y<0)
        pred=a[0].exp()*lin.squeeze(-1)+a[1].exp()*odds+a[4]*y.mean(1,keepdim=True)
        return (pred,lin.squeeze(2),u.squeeze(2)) if trace else pred
def train(name):
    d=OUT/name
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha=src()))
    F=features('train')
    from odds import extract,predict
    records={}
    for seed in SEEDS:
        (sp,y,Y),_=batch(F,streams(seed+100))
        with torch.no_grad():
            m=Joint().double()
            arm={'Last':'Full','Plain':'Closed'}.get(name,name)
            native=Head('pulse').double()
            info=extract(native,sp,y,arm,True)
            if name=='Plain':
                torch.testing.assert_close(m(sp,y,name),info['original'])
            else:
                raw,lin,u=m(sp,y,name,trace=True)
                k='res' if name in ['Last','Closed','Direct'] else 'cred'
                torch.testing.assert_close(lin,info['lin'])
                torch.testing.assert_close(u,info[k])
                torch.testing.assert_close(raw,predict(m.beta,cos(sp[1],sp[0]),y,lin,u))
        m=Joint()
        opt=torch.optim.Adam(m.parameters(),lr=.03)
        g=streams(seed+100)
        for j in range(96):
            (sp,y,Y),dig=batch(F,g,True)
            t=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            obj=loss(m(sp,y,name),Y)
            obj.backward()
            norm={k:p.grad.norm().item() for k,p in m.named_parameters() if p.grad is not None}
            assert torch.isfinite(obj) and math.isfinite(math.hypot(*norm.values()))
            opt.step()
            with (d/'steps.jsonl').open('a') as f:print(json.dumps(dict(seed=seed,j=j,dig=dig,obj=obj.item(),norm=norm,seconds=time.perf_counter()-t)),file=f)
        records[str(seed)]={k:p.detach().tolist() for k,p in m.named_parameters()}
        print(name,seed,flush=True)
    write(d/'models.json',records)
    seal(d)
def lock():
    sources={}
    for a in LIST:
        verify(OUT/a)
        assert get(OUT/a/'freeze.json')['sha']==src()
        sources[a]=sha(OUT/a/'manifest.json')
    d=OUT/'lock'
    d.mkdir(exist_ok=False)
    write(d/'selection.json',dict(utc=now(),sha=src(),sources=sources,query=sha(PRIOR/'queries'/'manifest.json')))
    seal(d)
@torch.no_grad()
def test(name):
    verify(OUT/'lock');verify(OUT/name);verify(PRIOR/'queries')
    rec=get(OUT/'lock'/'selection.json')
    assert rec['sha']==src() and rec['sources'][name]==sha(OUT/name/'manifest.json')
    assert rec['query']==sha(PRIOR/'queries'/'manifest.json')
    d=OUT/('test_'+name)
    d.mkdir(exist_ok=False)
    write(d/'open.json',dict(utc=now(),lock=sha(OUT/'lock'/'selection.json')))
    data=get(OUT/name/'models.json')
    with np.load(PRIOR/'queries'/'input.npz') as z:
        K,Q,W,t=[torch.from_numpy(z[k]) for k in ['K','Q','W','y']]
    store={};times={}
    def put(n,p):store.setdefault(n,[]).append(p.numpy())
    for seed in SEEDS:
        m=Joint().double()
        m.load_state_dict({k:torch.tensor(p,dtype=torch.double) for k,p in data[str(seed)].items()})
        k=f'{name}_{seed}'
        for j in range(0,256,8):
            s=slice(j,j+8)
            sp=old.k.spectral(K[s],Q[s],W[s])[:4]
            tick=time.perf_counter()
            p=m(sp,t[s],name)
            times.setdefault(k,[]).append(time.perf_counter()-tick)
            put(k,p)
            if name=='Full':
                put(k+'_off',m(sp,t[s],name,off=True))
                put(k+'_remove',m(sp,t[s],name,remove=True))
    assert all(np.isfinite(x).all() for x in store.values())
    np.savez(d/'pred.npz',**{k:np.concatenate(p) for k,p in store.items()})
    write(d/'times.json',times)
    seal(d)
if __name__=='__main__':{'train':train,'test':test,'lock':lock}[sys.argv[1]](*sys.argv[2:])
