from base import *
def compare():
    d=ROOT/'readout'
    d.mkdir(exist_ok=False)
    verify(ROOT/'audit')
    verify(ROOT/'semantic'/'audit')
    F=features('test')
    write(d/'freeze.json',dict(utc=now(),code=code(['READOUT.md','readout.py']),sources={str(k):sha(k/'manifest.json') for k in [ROOT/'audit',ROOT/'semantic'/'audit']}))
    summary={}
    for geo in GEOS:
        p=ROOT/('pred_'+geo)
        verify(p)
        verify(ROOT/'semantic'/('pred_'+geo))
        with np.load(p/'binary.npz') as f:K,Q,y,lin,ids=(torch.from_numpy(f[k]) for k in ['K','Q','y','linear','ids'])
        Y=torch.from_numpy(np.load(p/'binary_answers.npy'))
        mats=[]
        for seed in [1218321,1218322]:
            gen=streams(seed)
            mats.extend([batch(F,gen,True) for _ in range(16)])
        assert torch.equal(torch.cat([z[0] for z in mats]),ids)
        assert torch.equal(torch.cat([z[2] for z in mats]),y) and torch.equal(torch.cat([z[3] for z in mats]),Y)
        with np.load(p/'amp.npz') as f:
            assert np.array_equal(ids.numpy(),f['ids'])
            teacher=[]
            for seed in [1218321,1218322]:
                gen=streams(seed)
                teacher.extend([batch(F,gen) for _ in range(16)])
            assert np.array_equal(torch.cat([z[2] for z in teacher]).numpy(),f['y'])
            assert np.array_equal(torch.cat([z[3] for z in teacher]).numpy(),np.load(p/'amp_answers.npy'))
            assert (K==F[geo][ids][:,:128]).all() and (Q==F[geo][ids][:,128:]).all()
        def performance(x):
            return [float(((x>=.5)==Y).double().mean()),float((x>=.5).double().mean())]
        center=y.mean(1,keepdim=True)
        obj={'linear':performance(lin),'abs_response':performance(center+abs(lin-center)),
             'positive_support':float(y.sum(1).mean()),'positive_query':float(Y.mean())}
        X=K-K.mean(1,keepdim=True)
        def signed(t):
            avg=t.mean(1,keepdim=True)
            beta=torch.linalg.solve(X.mT@X+torch.eye(64,dtype=t.dtype),X.mT@(t-avg).unsqueeze(2))
            return ((Q-K.mean(1,keepdim=True))@beta).squeeze(2)+avg
        a,b=signed(2*y-1),signed(1-2*y)
        assert torch.equal(a,-b)
        obj['signed_complement']=float((((a>=0)==Y).double()+((b>=0)==(1-Y)).double()).mean()/2)
        obj['abs_complement']=float((((abs(a)>=.5)==Y).double()+((abs(b)>=.5)==(1-Y)).double()).mean()/2)
        with np.load(ROOT/'semantic'/('pred_'+geo)/'outputs.npz') as f:
            for arm in ARMS:
                for seed in SEEDS:
                    key=f'{geo}_{arm}_{seed}'
                    eq=torch.from_numpy(f[key+'chains']).mean(2)
                    native=torch.from_numpy(f[key+'pred'])
                    obj[key]=dict(uniform=performance(eq),weighted=performance(native))
        summary[geo]=obj
    write(d/'summary.json',summary)
    seal(d)
if __name__=='__main__':compare()
