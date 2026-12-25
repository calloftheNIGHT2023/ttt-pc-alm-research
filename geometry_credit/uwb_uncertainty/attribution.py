"""Offline reference decomposition. x is read only after predictions are sealed."""
from unc import *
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
    prev=m.copy();local=m.copy();flat=m.copy()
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
        pilot=(VT.swapaxes(-2,-1)@((s/(s*s+.04))[...,None]*(L.swapaxes(-2,-1)@z))).swapaxes(-2,-1)
        vhat=center+pilot-A;phat=length(vhat);post=Y-phat
        tr=np.sum(1./(s*s+.04),axis=2)[:,:,None,None]
        R2=(.01+(post*post).mean(2,keepdims=True))*tr
        risk=np.minimum(2*np.sqrt(R2),length(vhat/phat-U)*np.sqrt(R2)+.5*R2/phat)
        g=.04/(.04+risk*risk)
        write=.5*g*post;left=(1-.5*g)*m
        local=.5*(local+r);m=left+write;flat=.5*(flat+post)
        t0=gate[k]
        f=sum((t0[j]*r+.2*t0[j+1])*v for j,v in zip([0,2,4,6],[r,local,write,left]))
        weight=(1+f/(.04+r*r)).clip(0,2);step=weight*r
        nxt=(w+beta*(U*step).mean(2)+lam*origin)/(1+lam)
        # Audit reference position only after computing the action.
        B=z-eps-dot(U,x-center);b=z-dot(U,pilot)-post
        er=abs(B-b);E=length(x-center-pilot)
        bound=np.minimum(2*E,length(vhat/phat-U)*E+.5*E*E/phat)
        assert (er<=bound+1.e-10).all()
        bins=[];gbins=[]
        for j in range(8):
            take=a['route']==j
            ix=np.array_split(np.argsort(risk[take].ravel()),5)
            bins.append([np.square(er[take].ravel()[i]).mean() for i in ix])
            gbins.append([g[take].ravel()[i].mean() for i in ix])
        avg=np.sqrt(np.mean(bins,axis=0))*100
        rows.append(dict(seed=sd,k=k+1,raw_cm=rms(B),full_cm=rms(B-b),shrink_cm=rms(B-g*b),
            weighted_injection_cm=rms(g*(B-b)),radius_cm=rms(np.sqrt(R2)),pilot_cm=rms(E),
            radius_coverage=mean(E<=np.sqrt(R2)),risk_coverage=mean(er<=risk),gate_mean=mean(g),
            write_target_cm=rms(g*post-eps),plain_target_cm=rms(post-eps),
            memory_cm=rms(m-eps),flat_cm=rms(flat-eps),local_cm=rms(local-eps),
            **{f'q{j+1}_cm':val for j,val in enumerate(avg)},
            **{f'g{j+1}':val for j,val in enumerate(np.mean(gbins,axis=0))}))
        d=nxt-w;w=nxt;h=-alpha*d[:,:,None]+b0*beta*r*U
        tau=np.exp(np.clip(np.interp(k+1,[1,2,4,8],state['temps']),-8,2))
        energy=((Y-length(w[:,:,None]-A))**2).mean(2)
        prob=np.exp((energy.min(1,keepdims=True)-energy)/tau)
        pred=(prob*length(w[:,:,None]-Q[:,None])[...,0]).sum(1)/prob.sum(1)
        gaps.append(float(abs(pred-reference[key(sd,'U',k+1)]).max()))
    assert max(gaps)<1.e-8,gaps
    return rows,gaps
def run():
    guard();prev=verify(R/'pred')
    a=dict(np.load(R/'inputs/data.npz'))
    x=np.concatenate([data(n,'tag_pos_x tag_pos_y tag_pos_z')[a['row'][a['route']==j,4]] for j,n in enumerate(TEST)])
    pred=dict(np.load(R/'pred/raw.npz'));rows=[];gaps={}
    hist=get(R/'train/history.json')['train']
    for s in SEEDS:
        r,g=inspect(a,x,hist[str(s)+'_U']['weights'],pred,s)
        rows.extend(r);gaps[s]=g
    d=R/'diagnostic';d.mkdir()
    tab(d/'parts.csv',rows)
    write(d/'verify.json',dict(pred=prev,script=sha(Path(__file__)),spec=sha(H/'ATTRIBUTION.md'),max_abs_m=gaps))
    seal(d)
    print('max gaps',np.max(list(gaps.values())))
if __name__=='__main__':run()
