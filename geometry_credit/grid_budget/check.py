from solver import *
from scipy.special import softmax
from itertools import product
def witness():
    m=math.sinh(.3)/(math.exp(.5)+math.cosh(.3))
    x=-1.;curve=[]
    for i in range(1,17):
        x=1/7+.49*x+(.55/1.05-.49)*math.tanh(10*x)
        if i>=3:assert .082<x<.35 and .25*(math.tanh(x/2)-m)**2<.00131
        curve.append([x,.25*(math.tanh(x/2)-m)**2])
    assert (.15-.55*math.tanh(1.6))/1.05<-.3 and m*m/4>.00319
    return dict(mean=m,lower=m*m/4,curve=curve)
def main():
    d=R/'pre';d.mkdir(parents=True,exist_ok=False)
    write(d/'plan.json',dict(utc=now(),sha=frozen()))
    rng=np.random.default_rng(1219051)
    y=rng.standard_normal((3,3,4))
    S=np.array(list(product([-1.,1.],repeat=12))).reshape(-1,3,4)
    s=J*((S[:,1:]*S[:,:-1]).sum((1,2))+(S[:,:,1:]*S[:,:,:-1]).sum((1,2)))
    p=softmax(y.reshape(3,-1)@S.reshape(-1,12).T+s,1)@(S.reshape(-1,12)>0)
    diff=abs(exact(y).reshape(3,-1)-p).max()
    assert diff<1.e-12
    np.testing.assert_allclose(exact(y.transpose(0,2,1)).transpose(0,2,1),exact(y),atol=1e-12)
    line=y[:,:1,:]
    np.testing.assert_allclose(messages(line)[-1],exact(line),atol=1e-12)
    Y=torch.tensor(rng.normal(size=(2,N,N)));W=torch.tensor(rng.choice([-1.,1.],(2,C,N,N)))
    z=torch.tensor(exact(Y.numpy()));err={}
    for a in ARMS:
        m=Solver().double();pred=m(Y,W,a);loss(pred,z).backward()
        with torch.no_grad():
            torch.testing.assert_close(pred,m(Y,W.flip(1),a),atol=1e-11,rtol=0.)
            torch.testing.assert_close(pred+m(-Y,-W,a),torch.ones_like(pred),atol=1e-10,rtol=0.)
            tests=[(m.globals,0),(m.read,(0,0))]
            if a in ['Closed','MultiClosed']:tests.append((m.globals,1))
            else:tests.extend([(m.table,(0,0)),(m.table,(2,3)),(m.table,(1,4))])
            m.double()
            errors=[]
            for par,k in tests:
                ad=par.grad[k].item();v=par[k].item()
                par[k]=v+1.e-5;hi=loss(m(Y,W,a),z).item()
                par[k]=v-1.e-5;lo=loss(m(Y,W,a),z).item()
                par[k]=v;errors.append(abs((hi-lo)/2e-5-ad))
            assert max(errors)<1e-5,(a,errors)
            err[a]=errors
    with torch.no_grad():
        net=Solver().double()
        out,path=net(Y,W,'PC',trace=True)
        local=net(Y,W,'Local',path=path)
        torch.testing.assert_close(out[0],local[0])
        L,V=basis();A=V@np.diag(L)@V.T
        G=np.kron(np.eye(N),A)+np.kron(A,np.eye(N))
        l=path[0,0,0,0,0].item()
        T=net.table[0,3].exp().item()
        w=W.numpy();h=0.;compare=[]
        for i in range(1,17):
            q=w-h;t=np.tanh(q/T)
            activity=.25*q+.75*t
            h=(activity-q)/3.
            rhs=Y.numpy()[:,None]+l*(activity+h)
            w=np.linalg.solve(G+l*np.eye(N*N),rhs.reshape(-1,N*N).T).T.reshape(W.shape)
            if i in K:
                p=expit(w-h);x=2*p-1
                sim=(x[:,:,1:]*x[:,:,:-1]).sum((2,3))+(x[:,:,:,1:]*x[:,:,:,:-1]).sum((2,3))
                prob=(softmax(((x*Y.numpy()[:,None]).sum((2,3))+J*sim)/N,axis=1)[:,:,None,None]*p).sum(1)
                compare.append(abs(prob-out[K.index(i)].numpy()).max())
        assert max(compare)<1e-10
    write(d/'checks.json',dict(utc=now(),witness=witness(),brute=diff,grad=err,direct=compare))
    seal(d);print('PASS',diff,max(compare),flush=True)
if __name__=='__main__':main()
