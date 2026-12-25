from carry import *
import csv
from attribution import unpack
def rank(s,q):return (s>s[:,0:1]*q).sum(1)
def run():
    guard();audit_id=verify(R/'audit')
    a=dict(np.load(R/'inputs/data.npz'))
    A,Y=a['A'],a['Y']
    w=unpack(A,Y)
    v=w[:,:,None]-A[:,None];dist=np.linalg.norm(v,axis=-1)
    assert dist.min()>1.e-10
    U=v/dist[...,None]
    B=(np.eye(3)-U[...,None]*U[...,None,:])/dist[...,None,None]
    i,j=np.triu_indices(3);J=B[...,i,j]
    s=np.linalg.svd(U,compute_uv=False).reshape(-1,3)
    t=np.linalg.svd(np.concatenate([U,J],-1),compute_uv=False).reshape(-1,5)
    L,l,_=np.linalg.svd(np.concatenate([np.ones_like(A[:,:,:1]),A],-1),full_matrices=True)
    b=L[:,:,-1]
    closure=(b[:,None]*(Y[:,None]**2-dist**2)).sum(-1)
    rhs=(b*(Y**2-(A*A).sum(-1))).sum(-1)
    err=float(np.abs(closure-rhs[:,None]).max())
    assert err<1.e-9
    report=dict(audit=audit_id,script=sha(Path(__file__)),spec=sha(H/'RANK.md'),points=len(s),dmin=dist.min(),
                rel_singular=np.percentile(t[:,-1]/t[:,0],[0,1,50,99,100]).tolist(),invariance_gap_m2=err)
    for q in [1.e-9,1.e-6]:
        report[str(q)]={nm:np.bincount(rank(M,q),minlength=6).tolist() for nm,M in [('U',s),('U_H',t),('affine_per_window',l)]}
    with (R/'score/paired.csv').open() as f:raw=list(csv.DictReader(f))
    I=np.random.default_rng(1222516).integers(0,8,(20000,8));items=[]
    for sd in SEEDS:
        r={x['ref']:np.array([float(x[n]) for n in TEST]) for x in raw if x['scope']=='median_1.5' and int(x['seed'])==sd}
        for n in ['Now','Solo','Self','Fixed','Pool','Free','GN','LM']:
            v=r[n]-r['Reset'];lo,hi=np.quantile(v[I].mean(1),[.025,.975])
            items.append(dict(seed=sd,other=n,other_minus_Reset_cm2=v.mean(),lo=lo,hi=hi,wins=int((v>0).sum())))
    d=R/'rank';d.mkdir();write(d/'rank.json',report);tab(d/'reset.csv',items);seal(d)
    print(report)
if __name__=='__main__':run()
