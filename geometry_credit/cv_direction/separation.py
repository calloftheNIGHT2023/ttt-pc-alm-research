"""Exact 100 step verification with nonaxial starts and an independent native replay."""
from data import *
from fractions import Fraction as R
X=[(1,2),(2,-4),(3,2),(1,0)]
N=[21,21,21,1]
Q=[(-R(23,100),2),(R(32,100),-2)]
starts=[(R(2*j-31,1600),R(2*((13*j+5)%32)-31,1600)) for j in range(32)]
def exact(keep):
    states=[]
    for x,u in starts:
        h=[0]*4
        for step in range(100):
            a=[i*x+j*u-keep*c for (i,j),c in zip(X,h)]
            corr=[(R(3,4) if t<1 else R(1,10))*(1-t) for t in a]
            h=[R(4,5)*t for t in corr]
            target=[v+r+s for v,r,s in zip(a,corr,h)]
            dx,du=[2*sum(n*z[k]*t for n,z,t in zip(N,X,target)) for k in range(2)]
            x,u=(dx+22*x)/633,(du+22*u)/1051
        assert x>0 and u>0
        assert (R(23,200)<u/x<R(4,25)) if keep else (u/x<R(23,200))
        states.append((x,u))
    return states
def run():
    d=ROOT/'separation'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['SEPARATION.md','separation.py','signed_model.py']}))
    assert all(i+j*s>0 for i,j in X for s in (R(9,100),R(13,100)))
    assert all(R(0)<abs(a)<R(1,50) for w in starts for a in w)
    assert sum(n*i*j for n,(i,j) in zip(N,X))==0
    assert 2*sum(n*j for n,(i,j) in zip(N,X))==0
    assert 2*sum(n*i for n,(i,j) in zip(N,X))==254
    assert [2*sum(n*row[k]**2 for n,row in zip(N,X)) for k in range(2)]==[590,1008]
    # exp(5) <= partial series plus a geometric upper bound for its remaining tail.
    upper=sum(R(5**j,math.factorial(j)) for j in range(21))+R(5**21,math.factorial(21))/(1-R(5,22))
    assert upper<149
    bound=R(1,50)/(R(25400,21+799*149)-R(1,50))
    assert 0<bound<R(104,1000)
    states={arm:exact(arm=='Full') for arm in ('Full','Reset')}
    def tensor(x):return torch.tensor([[float(a),float(b)] for a,b in x],dtype=torch.double)
    def pairs(x):return torch.cat([x,-x])
    K=pairs(tensor([row for row,n in zip(X,N) for _ in range(n)]))
    Z=pairs(tensor(Q).repeat(16,1))
    y=torch.sign(K[:,0])[None]
    W=tensor(starts).T
    sp=old.k.spectral(K[None],Z[None],W[None])[:4]
    model=Signed().double()
    model.phi[:5]=torch.tensor([math.log(21/799),math.log(21/799),math.log(4),math.log(3),-math.log(9)],dtype=torch.double)
    model.table[:,0]=-math.log(799)
    report={'direct_upper':str(bound)}
    for arm in ['Full','Reset','Direct','DirectMax','DirectVaried']:
        if arm=='DirectMax':
            model.table[:,0]=5.
            model.phi[3:5]=torch.tensor([100.,0.])
        if arm=='DirectVaried':
            model.table[:,0]=torch.linspace(-16.,5.,100)
            model.table[:,1:]=1.
            model.phi[3:5]=torch.tensor([-3.,5.])
        p,rec=model(sp,y,arm if arm in states else 'Direct',trace=True)
        w=rec['w'][0].T
        ratio=w[:,1]/w[:,0]
        err=None
        if arm in states:
            target=tensor(states[arm])
            err=float((target-w).abs().max())
            assert err<1e-12
        else:assert (w[:,0]>0).all() and ratio.abs().max()<float(bound)
        correct=[]
        for t in [.13,.09]:
            truth=Z[:,0]+t*Z[:,1]>0
            correct.append(int(((p[0]>0)==truth).sum()))
        assert correct==([64,32] if arm=='Full' else [32,64])
        report[arm]=dict(range=[float(ratio.min()),float(ratio.max())],correct=correct,max_error=err,
                         min_margin=float(rec['chain'].abs().min()))
    write(d/'checks.json',report)
    seal(d)
    print(report)
if __name__=='__main__':
    with torch.no_grad():run()
