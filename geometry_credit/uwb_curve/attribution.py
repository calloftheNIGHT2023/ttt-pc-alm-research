"""Offline reference decomposition. x is read only after predictions are sealed."""
from curve import *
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
    origin=unpack(A,Y);w=origin;d=0.;A=A[:,None];Y=Y[:,None,:,None]
    h=np.zeros((len(x),8,5,3));m=np.zeros_like(h[...,:1])
    x=x[:,None,None,:];eps=Y-length(x-A)
    clean=m.copy();leak=m.copy();raw=m.copy();after=m.copy()
    def mean(v):
        return np.mean([v[a['route']==j].mean() for j in range(8)])
    def rms(v):return 100*np.sqrt(mean(v*v))
    rows=[];gaps=[]
    for k,t in enumerate(ctrl):
        lam=np.exp(np.clip(t[0],-9,3))
        beta,alpha,b0=1/(1+np.exp(-t[2:5]))
        center=(w+.95*np.tanh(t[5])*d)[:,:,None];diff=center-h-A
        U=diff/length(diff);r=Y-length(diff);z=r-dot(U,h)
        L,s,VT=np.linalg.svd(U,full_matrices=False)
        H=(L*(s*s/(s*s+.0001))[:,:,None,:])@L.swapaxes(-2,-1)
        def P(v):return v-H@v
        pilot=(VT.swapaxes(-2,-1)@((s/(s*s+.0001))[...,None]*(L.swapaxes(-2,-1)@z))).swapaxes(-2,-1)
        target=dot(U,x-center)
        B=z-eps-target
        b=length(center+pilot-A)-length(diff)-dot(U,h+pilot)
        assert min(B.min(),b.min())>-1.e-10
        pb=P(B);res=P(B-b);p=P(z-b);l=H@m
        before=H@raw;post=H@after
        raw=before+pb;after=post+res
        clean=H@clean+P(eps);leak=H@leak+P(target)
        m=p+l
        assert abs(m-clean-leak-after).max()<1.e-9
        assert abs((pb*pb-res*res)-(2*pb*P(b)-P(b)**2)).max()<1.e-9
        # Keep reference positions separate from all forward computations.
        coef=gate[k];den=.04+r*r
        f=(coef[0]*r*r+.2*coef[1]*r+coef[2]*r*p+.2*coef[3]*p)/den
        gain=coef[4]+.2*coef[5]*r/den
        step=(1+f).clip(0,2)*r+gain*((H@b)+l)
        act=beta*(U*gain*l).mean(2)/(1+lam)
        nxt=(w+beta*(U*step).mean(2)+lam*origin)/(1+lam)
        d=nxt-w;w=nxt;h=-alpha*d[:,:,None]+b0*beta*r*U
        rows.append(dict(seed=sd,k=k+1,raw_cm=rms(pb),corrected_cm=rms(res),past_raw_cm=rms(before),
                   past_corrected_cm=rms(post),bias_rms_cm=rms(clean),leak_cm=rms(leak),
                   step_cm=rms(np.sqrt(norm2(act))),current_err_cm=rms(eps-p),history_err_cm=rms(eps-m),
                   noise_only_pilot_cm=rms((VT.swapaxes(-2,-1)@((s/(s*s+.0001))[...,None]*(L.swapaxes(-2,-1)@eps)))),
                   improvement_cm2=1.e4*mean(pb**2-res**2),
                   **{n:1.e4*(pb**2-res**2)[a['route']==i].mean() for i,n in enumerate(TEST)}))
        tau=np.exp(np.clip(np.interp(k+1,[1,2,4,8],state['temps']),-8,2))
        energy=((Y-length(w[:,:,None]-A))**2).mean(2)
        prob=np.exp((energy.min(1,keepdims=True)-energy)/tau)
        pred=(prob*length(w[:,:,None]-Q[:,None])[...,0]).sum(1)/prob.sum(1)
        gaps.append(float(abs(pred-reference[key(sd,'Curve',k+1)]).max()))
    assert max(gaps)<1.e-8,gaps
    return rows,gaps
def run():
    guard();prev=verify(R/'pred')
    a=dict(np.load(R/'inputs/data.npz'))
    x=np.concatenate([data(n,'tag_pos_x tag_pos_y tag_pos_z')[a['row'][a['route']==j,4]] for j,n in enumerate(TEST)])
    pred=dict(np.load(R/'pred/raw.npz'));rows=[];gaps={}
    hist=get(R/'train/history.json')['train']
    for s in SEEDS:
        r,g=inspect(a,x,hist[str(s)+'_Curve']['weights'],pred,s)
        rows.extend(r);gaps[s]=g
    d=R/'diagnostic';d.mkdir()
    tab(d/'parts.csv',rows)
    write(d/'verify.json',dict(pred=prev,script=sha(Path(__file__)),spec=sha(H/'ATTRIBUTION.md'),max_abs_m=gaps))
    seal(d)
    print('max gaps',np.max(list(gaps.values())))
if __name__=='__main__':run()
