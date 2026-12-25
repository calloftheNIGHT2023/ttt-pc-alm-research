"""Independent numpy implementation of a single episode."""
from data_uwb import *
def initialize(A,y):
    B=A[:3];o=B.mean(0)
    L=B-o
    q=(np.square(L).sum(1)-y[:3]**2)/2
    p=o+np.linalg.pinv(L)@(q-q.mean())
    v=np.cross(B[1]-B[0],B[2]-B[1]);v/=np.linalg.norm(v)
    u=B[1]-B[0];u/=(u@u)**.5
    h=np.sqrt(np.clip(np.mean(y[:3]**2-np.square(B-p).sum(1)),.15**2,16))
    p=o+(p-o)/max(np.linalg.norm(p-o)/6,1)
    return np.array([p+f*h*s*v+g*.35*u for f,g in [(1,0),(.5,0),(1.5,0),(1,1)] for s in [1,-1]])
def run(A,y,Q,name,seed,allpars,path=None):
    pars=allpars.get(f'{name}_{seed}',{}).get('params',{})
    if name in ['Copy','Cut','Zero']:pars=allpars[f'PC_{seed}']['params']
    P=initialize(A,y)
    n=lambda u:np.linalg.norm(u,axis=-1)
    sigmoid=lambda x:1/(1+np.exp(-x))
    def read(w,j):
        tau=np.exp(np.clip(pars.get('temps',[np.log(.04)]*4)[j],-8,2))
        loss=np.mean((n(w[:,None]-A)-y)**2,axis=1)
        a=np.exp((loss.min()-loss)/tau)
        a/=a.sum()
        return a@n(w[:,None]-Q),a@w
    out=[];pos=[];lamlist=[]
    if name in ['Closed','Multi','Mirror']:
        states=P
        if name!='Mirror':
            c=A.mean(0);X=A-c
            b=((X*X).sum(1)-y*y)/2
            lam=np.exp(np.clip(pars['lam'],-10,5))
            z=np.vstack([X,np.sqrt(lam)*np.eye(3)])
            states=np.array([c+np.linalg.lstsq(z,np.r_[b-b.mean(),np.sqrt(lam)*(p-c)],rcond=None)[0] for p in (P if name=='Multi' else c[None])])
        for j in range(4):
            u,v=read(states,j);out.append(u);pos.append(v)
    else:
        states=P.copy();previous=P.copy();h=np.zeros((8,5,3));before=np.zeros(8)
        for k in range(8):
            b,r,t,d,e,m,s=pars['ctrl'][k] if name!='LM' else [-2.3,0,1.4,.8,.8,0,np.log(.25)]
            lam=np.exp(np.clip(b+r*before,-9,3)) if path is None else path[k]
            lamlist.append(lam)
            u=sigmoid(t);g=sigmoid(d)
            if name in ['Robust','GN','LM']:
                vec=states[:,None]-A
                J=vec/n(vec)[:,:,None]
                res=y-n(vec)
                weight=np.ones_like(res) if name!='Robust' else 1/(1+(res/np.exp(np.clip(s,-5,2)))**2)
                step=[]
                for i in range(8):
                    mat=np.vstack([J[i]*np.sqrt(weight[i,:,None]),np.eye(3)*np.sqrt(lam[i])])
                    rhs=np.r_[res[i]*np.sqrt(weight[i]),0,0,0]
                    step.append(np.linalg.lstsq(mat,rhs,rcond=None)[0])
                states=states+np.array(step)*(1 if name=='LM' else 1.3*u)
            else:
                mom=.95*np.tanh(m)*(states-previous) if name in ['Free','Weighted','Global'] else 0.
                center=(states+mom)[:,None]-h
                vec=center-A
                res=y-n(vec)
                projection=A+vec*(y/n(vec))[:,:,None]
                change=u*(projection-center)
                if name=='Weighted':
                    weights=np.exp(-sigmoid(s)*abs(res)/.2)
                    agg=(change*weights[:,:,None]).sum(1)/weights.sum(1,keepdims=True)
                else:agg=change.mean(1)
                update=(agg+lam[:,None]*(P-states))/(1+lam[:,None])
                previous=states;states=states+update
                if name in ['Cut','PC','Vector','Copy','Free']:
                    h=change*(sigmoid(e) if name=='Free' else g)-g*update[:,None]
                    if name=='Cut':h=h.mean(1,keepdims=True)
                elif name in ['Weighted','Global']:h=(sigmoid(e)*agg-g*update)[:,None]
            before=np.log(.01+np.mean(res*res,axis=1))
            if k+1 in K:
                a,b=read(states,K.index(k+1));out.append(a);pos.append(b)
    return np.array(out),np.array(pos),lamlist
