from blocks import *
ARMS_POOL=['Full','Reset','Dynamic','MultiClosed']
def predict():
    from solver_dct import torch,restore,spec
    d=ROOT/'pool'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(utc=now(),sha={k:sha(HERE/k) for k in ['pooling.py','POOLING.md','solver_dct.py','blocks.py']},
        parents={k:verify(ROOT/k) for k in ['queries','audit','lock']+['test_'+k for k in ARMS_POOL]+ARMS_POOL}))
    x=dict(np.load(ROOT/'queries'/'input.npz'))
    sel=get(ROOT/'lock'/'selection.json')
    with torch.no_grad():
        for arm in ARMS_POOL:
            ref=dict(np.load(ROOT/('test_'+arm)/'pred.npz'))
            for seed in SEEDS:
                key=f'{arm}_{seed}'
                k=sel['models'][key]
                ck=ROOT/arm/k['name']
                assert sha(ck)==k['sha']
                model=restore(ck)
                outs={}
                for i in range(0,2048,64):
                    s=slice(i,i+64)
                    sp=spec(x,s)
                    def save(n,p,trace):
                        np.testing.assert_allclose(p.numpy(),ref[n][s],rtol=0,atol=1e-12)
                        for col in ['chain','weights']:outs.setdefault(n+'_'+col,[]).append(trace[col].numpy())
                    p,h=model(sp,arm,trace=True)
                    save(key,p,h)
                    if arm=='Full':save(key+'_path',*model(sp,'Reset',trace=True,path=h['path']))
                np.savez(d/(key+'.npz'),**{n:np.concatenate(a) for n,a in outs.items()})
    seal(d)
def score():
    d=ROOT/'pool'
    parent=verify(d)
    for k,h in get(d/'freeze.json')['parents'].items():assert verify(ROOT/k)==h
    Y=np.load(ROOT/'queries'/'answers.npy')
    ok=Y!=0
    ref=get(ROOT/'audit'/'summary.json')
    out={};rows={}
    def loss(p):return -np.log2(np.maximum(1e-15,p))
    for file in sorted(d.glob('*.npz')):
        a=dict(np.load(file))
        for col in a:
            if not col.endswith('_chain'):continue
            n=col[:-6]
            p=a[col]
            w=a[n+'_weights'][:,None,:]
            np.testing.assert_allclose(w.sum(2),1.,atol=1e-12,rtol=0)
            t=np.where(Y[:,:,None]>0,p,1-p)
            U=loss(t).mean(2)
            weighted=(loss(t)*w).sum(2)
            start=loss((np.maximum(t,1e-15)*w).sum(2))
            S=U-weighted
            J=weighted-start
            assert J.min()>-1.e-12
            L=loss(np.clip((t*w).sum(2),1e-6,1-1e-6))
            C=L-start
            equal=loss(np.clip(t.mean(2),1e-6,1-1e-6))
            fields=dict(U=U,S=S,J=J,C=C,L=L,equal=equal)
            out[n]={k:float(v[ok].mean()) for k,v in fields.items()}
            rows[n]=np.column_stack([ok.sum(1)]+[(v*ok).sum(1) for v in fields.values()])
            np.testing.assert_allclose(L,U-S-J+C,atol=1e-12,rtol=0)
            assert abs(out[n]['L']-ref['means'][n][0])<1e-10
    dest=ROOT/'pool_audit'
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/'tasks.npz',**rows)
    write(dest/'summary.json',dict(utc=now(),src=parent,results=out))
    seal(dest)
    print('PASS',verify(dest))
if __name__=='__main__':{'predict':predict,'score':score}[sys.argv[1]]()
