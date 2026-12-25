from common import *
import csv
def main():
    src=verify(OUT/'audit')
    y=np.load(OUT/'queries'/'answers.npy')
    ok=y!=0
    s=get(OUT/'audit'/'summary.json')['means']
    res=[]
    for arm in TRAIN:
        rows=[]
        for seed,init,key in names(arm):
            with np.load(OUT/('test_'+arm)/(key+'.npz')) as z:
                def L(n):
                    p=z[n][ok]
                    return -np.log2(np.where(y[ok]>0,p,1-p))
                a=L('p4');c=L('p100');r=L('p')
                b=z['gate'][ok]
                terms=[b.mean()*(c-a).mean(),((b-b.mean())*(c-a)).mean(),(b*a+(1-b)*c-r).mean()]
                assert terms[2]>=-1e-12
                assert abs(sum(terms)-s[key]['p100']+s[key]['bits'])<1e-10
                rows.append([*terms,sum(terms)])
                res.append([key,*rows[-1]])
        res.append([arm,*np.mean(rows,0)])
        print(arm,np.round(np.mean(rows,0),7))
    d=OUT/'time_account';d.mkdir(exist_ok=False)
    with (d/'terms.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','average','covariance','mix','total'])
        w.writerows(res)
    write(d/'source.json',dict(src=src,sha={k:sha(DIR/k) for k in ['TIME.md','time_account.py']}))
    seal(d)
if __name__=='__main__':main()
