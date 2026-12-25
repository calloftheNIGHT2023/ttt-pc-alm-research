from settings import *
import csv
def main():
    root=verify(OUT/'audit')
    info=get(OUT/'audit'/'summary.json')
    y=np.load(OUT/'queries'/'answers.npy')
    ok=y!=0;truth=y[ok]>0
    rows=[]
    for arm in ['Joint','Dynamic']:
        group=[]
        for seed,init,key in names(arm):
            d=OUT/('test_'+arm)
            assert verify(d)==get(OUT/'replay'/'checks.json')['parents'][arm]
            with np.load(d/(key+'.npz')) as z:
                def getp(k):return z[k][ok]
                def loss(p):return -np.log2(np.where(truth,p,1-p))
                u,p,w,v=map(getp,['mix','post','omega','p'])
                a=loss(u);b=loss(p);c=loss(v)
                j=(1-w)*a+w*b-c
                r=w*(a-b)
                np.testing.assert_allclose(j+r,a-c,atol=1e-12)
                x=(u>=.5)!=truth;t=(p>=.5)!=truth
                result=[a.mean(),c.mean(),r.mean(),j.mean(),(a-c).mean(),(x!=t).mean()]+[((a-c)*k).mean() for k in [~x&~t,x&~t,~x&t,x&t]]
                assert abs(sum(result[-4:])-result[4])<1e-10
                rows.append([key,*result]);group.append(result)
        avg=np.mean(group,0)
        assert abs(avg[1]-info['results'][arm+'/avg']['bits'])<1e-10
        print(arm,np.round(avg,7))
        rows.append([arm,*avg])
    d=OUT/'account';d.mkdir(exist_ok=False)
    write(d/'source.json',dict(parent=root,sha={k:sha(DIR/k) for k in ['account.py','ATTRIBUTION.md']}))
    with (d/'attribution.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['model','mix','final','random','Jpost','gain','opposite','bothRight','onlyMixWrong','onlyPostWrong','bothWrong'])
        w.writerows(rows)
    seal(d)
if __name__=='__main__':main()
