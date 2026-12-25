from select_core import *
def main():
    assert verify(H/'evidence')=='d1b0f60e35ffa5c563964b36a6134502c4f20d86ec3f2eb7d80c7843917359cd'
    for k,h in get(H/'evidence/chain.json').items():assert verify(R/k)==h
    a=dict(np.load(R/'inputs/data.npz'));y=np.load(R/'score/truth.npy')
    C=dict(np.load(R/'pred/intervene.npz'))
    def avg(x):return np.mean([x[a['route']==j].mean() for j in range(4)])
    rows=[]
    for s in SEEDS:
        T=C[f'{s}_trace'][-1]
        g=(T[:,:,:,0]-T[:,:,:,1]).mean(1);r=T[:,:,:,3].mean(1)
        mse=lambda nm:np.mean((C[f'{s}_'+nm]-y)**2,1)
        gain=np.stack([mse(f'restore{j}')-mse('original') for j in range(5)],1)
        assert np.all(r!=0)
        for name,mask in [('neg',r<0),('pos',r>0)]:
            mass=avg(mask)
            cond=lambda x:avg(x*mask)/mass
            rows.append(dict(seed=s,sign=name,mass=mass,mean_change=cond(g),up=cond(g>0),helps=cond(gain>1e-12),
                             gain=audit.resample(a,(mask*gain).mean(1))))
    res=dict(rows=rows,source=sha(Path(__file__)),plan=sha(H/'SIGN.md'))
    if not (H/'sign.json').exists():write(H/'sign.json',res)
    assert get(H/'sign.json')==res
    for r in rows:print(r)
if __name__=='__main__':main()
