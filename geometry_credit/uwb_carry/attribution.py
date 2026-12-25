"""Offline reference decomposition. x is read only after predictions are sealed."""
from carry import *
def norm2(v):return (v*v).sum(axis=-1,keepdims=True)
def length(v):return np.sqrt(norm2(v))
def dot(x,y):return (x*y).sum(axis=-1,keepdims=True)
def unpack(A,Y):
    a,b,c=A.transpose(1,0,2)[:3]
    u=(b-a)/length(b-a);n=np.cross(u,c-a);n=n/length(n);v=np.cross(n,u)
    s=(Y[:,0:1]**2-Y[:,1:2]**2+norm2(b-a))/(2*length(b-a))
    t=((Y[:,0:1]**2-Y[:,2:3]**2+norm2(c-a))/2-s*dot(c-a,u))/dot(c-a,v)
    q=a+s*u+t*v;origin=(a+b+c)/3
    h=np.sqrt(np.mean(Y[:,:3]**2-norm2(A[:,:3]-q[:,None])[...,0],1,keepdims=True).clip(.15**2,16))
    q=origin+(q-origin)*np.minimum(1.,6/np.maximum(1.e-10,length(q-origin)))
    return np.stack([q+n*h*t for t in (1,-1,.5,-.5,1.5,-1.5)]+[q+.35*u+n*h*t for t in (1,-1)],1)
def inspect(a,x,state,reference,sd):
    A,Y,Q=(a[k] for k in ('A','Y','Q'))
    ctrl=np.array(state['ctrl']);gate=np.array(state['coeff'])
    p=unpack(A,Y);w=p;d=0.;A=A[:,None];Y=Y[:,None,:,None]
    h=np.zeros((len(x),8,5,3));m=np.zeros_like(h[...,:1])
    x=x[:,None,None,:];eps=Y-length(x-A)
    true=m.copy();ridge=m.copy();curve=m.copy()
    def mean(v):
        return np.mean([v[a['route']==j].mean() for j in range(8)])
    def rms(v):return 100*np.sqrt(mean(v*v))
    rows=[];gaps=[]
    for k,t in enumerate(ctrl):
        lam=np.exp(np.clip(t[0],-9,3))
        beta,alpha,b=1/(1+np.exp(-t[2:5]))
        center=(w+.95*np.tanh(t[5])*d)[:,:,None];diff=center-h-A
        U=diff/length(diff);r=Y-length(diff);z=r-dot(U,h)
        # Independent spectral construction of H using the left singular vectors.
        L,s,_=np.linalg.svd(U,full_matrices=False)
        H=(L*(s*s/(s*s+.0001))[:,:,None,:])@L.swapaxes(-2,-1)
        def P(v):return v-H@v
        cur=P(z);l=H@m
        ht=H@true;hr=H@ridge;hc=H@curve
        linear=dot(U,x-center)
        true=ht+P(eps);ridge=hr+P(linear);curve=hc+P(z-eps-linear)
        m=cur+l
        assert np.max(np.abs(m-true-ridge-curve))<1.e-10
        g=(eps-cur)**2-(eps-m)**2
        assert np.max(np.abs(g-(2*(eps-cur)*l-l*l)))<1.e-9
        rows.append(dict(seed=sd,k=k+1,old_cm=rms(l),bias_cm=rms(ht),leak_cm=rms(hr),
                         curvature_cm=rms(hc),snapshot_err_cm=rms(eps-cur),carry_err_cm=rms(eps-m),
                         improvement_cm2=1.e4*mean(g),**{n:1.e4*g[a['route']==i].mean() for i,n in enumerate(TEST)}))
        c=gate[k]
        f=(c[0]*r*r+.2*c[1]*r+c[2]*r*m+.2*c[3]*m)/(.04+r*r)
        step=((1+f).clip(0,2)*r*U).mean(2)
        nxt=(w+beta*step+lam*p)/(1+lam)
        d=nxt-w;w=nxt;h=-alpha*d[:,:,None]+b*beta*r*U
        tau=np.exp(np.clip(np.interp(k+1,[1,2,4,8],state['temps']),-8,2))
        energy=((Y-length(w[:,:,None]-A))**2).mean(2)
        prob=np.exp((energy.min(1,keepdims=True)-energy)/tau)
        pred=(prob*length(w[:,:,None]-Q[:,None])[...,0]).sum(1)/prob.sum(1)
        gaps.append(float(abs(pred-reference[key(sd,'Carry',k+1)]).max()))
    assert max(gaps)<1.e-8,gaps
    return rows,gaps
def run():
    guard();prev=verify(R/'pred')
    a=dict(np.load(R/'inputs/data.npz'))
    x=np.concatenate([o.data(n,'tag_pos_x tag_pos_y tag_pos_z')[a['row'][a['route']==j,4]] for j,n in enumerate(TEST)])
    pred=dict(np.load(R/'pred/raw.npz'));rows=[];gaps={}
    hist=get(R/'train/history.json')['train']
    for s in SEEDS:
        r,g=inspect(a,x,hist[str(s)+'_Carry']['weights'],pred,s)
        rows.extend(r);gaps[s]=g
    d=R/'diagnostic';d.mkdir()
    tab(d/'parts.csv',rows)
    write(d/'verify.json',dict(pred=prev,script=sha(Path(__file__)),spec=sha(H/'ATTRIBUTION.md'),max_abs_m=gaps))
    seal(d)
    print('max gaps',np.max(list(gaps.values())))
if __name__=='__main__':run()
