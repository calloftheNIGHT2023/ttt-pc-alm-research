from common import *
def main():
    parent=verify(OUT/'audit')
    a=get(OUT/'audit'/'summary.json')
    y=np.load(OUT/'queries'/'answers.npy')
    ok=y!=0
    def loss(p):return -np.log2(np.maximum(np.where(y>0,p,1-p),1.e-15))
    groups={};cross={}
    for arm in TRAIN:
        for seed,init,key in names(arm):
            with np.load(OUT/('test_'+arm)/(key+'.npz')) as z:
                p=z['p'];early=z['p4'];last=z['p100']
                end=loss(last);begin=loss(early);final=loss(p)
                np.testing.assert_allclose(final[ok].mean(),a['means'][key]['bits'],atol=1e-10,rtol=0)
                e=(early>=.5)!=(y>0);l=(last>=.5)!=(y>0);w=(p>=.5)!=(y>0)
                assert not ((e==l)&(l!=w)&ok).any()
                gap=early-last
                threshold=(.5-last)/np.where(gap==0,1,gap)
                pred=np.where(gap>0,z['gate']>=threshold,z['gate']<=threshold)
                assert not ((pred!=(p>=.5))&(gap!=0)&ok&(abs(p-.5)>1.e-13)).any()
                b={}
                for n,mask in [('both_right',~e&~l),('both_wrong',e&l),('early_wrong',e&~l),('late_wrong',~e&l)]:
                    u=mask&ok
                    b[n]=[int(u.sum()),int((w&u).sum()),float((end-final)[u].sum())]
                cross[key]=b
                if arm!='Full':continue
                def charge(pre):
                    c=z[pre+'chain']
                    u=np.zeros_like(y)
                    for i in range(32):u+=loss(c[:,:,i])/32
                    return np.stack([u,loss(c.mean(2).clip(1e-6,1-1e-6)),loss(z[pre+'p100']),loss(z[pre+'p']),((z[pre+'p']>=.5)!=(y>0)).astype(float)],2)
                change=charge('')-charge('Shared_')
                keep=(z['sd25']<.001)&(z['Shared_sd25']>=.001)
                groups[key]={k:[int(t.sum()),*change[t].sum(0).tolist()] for k,t in [('recovered',keep&ok),('rest',~keep&ok)]}
    d=OUT/'diagnostics';d.mkdir(exist_ok=False)
    write(d/'summary.json',dict(parent=parent,sha={k:sha(DIR/k) for k in ['contrast.py','CONTRAST.md']},cross=cross,groups=groups))
    seal(d)
    for n in ['recovered','rest']:
        a=np.sum([v[n] for v in groups.values()],0)
        print(n,a[0],a[1:]/a[0])
    for arm in TRAIN:
        q={n:np.sum([b[n] for k,b in cross.items() if k.startswith(arm+'_')],0) for n in next(iter(cross.values()))}
        print(arm,'wrong at both',q['both_wrong'][0]/4,'fixed',(q['late_wrong'][0]-q['late_wrong'][1])/4,'broken',q['early_wrong'][1]/4)
if __name__=='__main__':main()
