from audit_ret import *
from scipy.linalg import qr,solve_triangular,svdvals
D=Path(os.environ['JOINT_ROOT'])
P=Path(os.environ['ODDS_ROOT'])
def probe():
    from common_ret import features,torch,old
    from joint import Joint
    d=D/'images_rank'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha={k:sha(HERE/k) for k in ['REAL_PROBE.md','JOINT_PROBE.md','joint_probe.py']},scores=verify(D/'audit')))
    summary=get(D/'audit'/'summary.json')
    assert verify(D/'test_Full')==summary['sha']['test_Full']
    assert verify(D/'Full')==summary['sha']['Full']
    assert verify(P/'queries')==get(D/'lock'/'selection.json')['query']
    bank=features('train')['raw'][:768].numpy()
    raw=features('test')['raw'].numpy()
    z=dict(np.load(P/'queries'/'input.npz'))
    params=get(D/'Full'/'models.json')
    out={};rows=[]
    with np.load(D/'test_Full'/'pred.npz') as model,torch.no_grad():
        for seed in SEEDS:
            key=f'Full_{seed}'
            m=Joint().double()
            m.load_state_dict({k:torch.tensor(v,dtype=torch.double) for k,v in params[str(seed)].items()})
            v=m.beta.numpy()
            us=[]
            for j in range(0,256,8):
                s=slice(j,j+8)
                x,q,w,y=[torch.from_numpy(z[k][s]) for k in ['K','Q','W','y']]
                sp=old.k.spectral(x,q,w)[:4]
                a,lin,u=m(sp,y,'Full',trace=True)
                np.testing.assert_allclose(a.numpy(),model[key][s],atol=1.e-12)
                us.append(u.numpy())
            pred=[]
            for i,(K,Q,y,u) in enumerate(zip(z['K'],z['Q'],z['y'],np.concatenate(us))):
                b=raw[z['ids'][i,:128]].mean(0)
                np.testing.assert_allclose(raw[z['ids'][i]]-b,np.vstack([K,Q]),atol=1.e-12)
                X=np.vstack([bank-b,Q])
                tau=np.exp(v[2])
                E=np.exp(tau*(cos(X,K)-1))
                A=E/E.sum(1,keepdims=True)
                M=np.column_stack([X,A,E])
                def read(a):return np.exp(v[1])*np.log((E@((y>0)*a)+1e-8*np.exp(-tau))/(E@((y<0)*a)+1e-8*np.exp(-tau)))
                delta=read(np.exp(v[3]*y*u))-read(np.ones_like(u))
                np.testing.assert_allclose(delta[768:],model[key][i]-model[key+'_remove'][i],atol=1.e-10)
                U,R=qr(M[:768],mode='economic')
                s=svdvals(R)
                assert s[-1]>1.e-11*s[0]
                w=solve_triangular(R,U.T@delta[:768])
                residual=delta-M@w
                pred.append(model[key+'_remove'][i]+M[768:]@w)
                sol,_,rank,_=np.linalg.lstsq(np.vstack([R,M[768:]]),np.r_[U.T@delta[:768],delta[768:]],rcond=1e-11)
                err=delta-M@sol
                rows.append([key,i,rank,s[-1],s[0]/s[-1],np.linalg.norm(M.T@err),np.sqrt(np.mean(residual[:768]**2)),
                             np.sqrt(np.mean(residual[768:]**2)),np.sqrt(np.mean(err**2)),np.sqrt(np.mean(delta**2))])
            out[key]=np.stack(pred)
            print(key,flush=True)
    with (d/'cert.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['model','task','rank','smin','cond','normal','train','query','joint','signal']);w.writerows(rows)
    np.savez(d/'proj.npz',**out)
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    verify(d)
def score():
    a=D/'images_rank'
    hd=verify(a)
    assert get(a/'freeze.json')['scores']==verify(D/'audit')
    Y=np.load(P/'queries'/'answers.npy')
    rng=np.random.default_rng(1218631)
    ix=np.hstack([rng.integers(i,i+128,(5000,128)) for i in [0,128]])
    rec={};rows=[]
    with (a/'cert.csv').open() as f:cert=list(csv.DictReader(f))
    with np.load(a/'proj.npz') as z,np.load(D/'test_Full'/'pred.npz') as full:
        for k in z.files:
            p=full[k];q=z[k]
            v=summarize(p,q,Y,ix)
            v['cert']={n:[float(fn([float(r[n]) for r in cert if r['model']==k])) for fn in [np.min,np.median,np.max]] for n in list(cert[0])[2:]}
            v['acc']=float(((q>=0)==(Y>0)).mean())
            v['loss_proj']=float(np.logaddexp(0,-Y*q).mean())
            rec[k]=v
            print(k,v['delta'],v['loss'],v['cert']['joint'],v['cert']['query'],v['fixed'],v['broken'])
            for i in range(256):rows.append([k,i,((q[i]>=0)==(Y[i]>0)).mean(),np.logaddexp(0,-Y[i]*q[i]).mean()])
    d=D/'image_audit'
    d.mkdir(exist_ok=False)
    write(d/'summary.json',dict(images=hd,details=rec))
    with (d/'tasks.csv').open('x',newline='') as f:
        h=csv.writer(f);h.writerow(['model','task','accuracy','loss']);h.writerows(rows)
    write(d/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),sha=files(d)))
    print('PASS',verify(d))
if __name__=='__main__':{'probe':probe,'score':score}[sys.argv[1]]()
