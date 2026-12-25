from unc import *
import csv
def rows(section,n):
    with (R/section/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def run():
    guard()
    links={n:verify(R/n) for n in ['score','audit','diagnostic']}
    paired=rows('score','paired')
    parts=rows('diagnostic','parts')
    curves=rows('score','curves')
    totals=[];checks=[];same=[]
    for s in SEEDS:
        p=[r for r in parts if int(r['seed'])==s]
        assert len(p)==8
        val={}
        for k in p[0]:
            if k in ['seed','k']:continue
            x=np.array([float(r[k]) for r in p])
            val[k]=np.sqrt(np.mean(x**2)) if k.endswith('_cm') else x.mean()
        totals.append(dict(seed=s,**val))
        def lookup(sc,n):
            return next((r for r in paired if int(r['seed'])==s and r['scope']==sc and r['ref']==n),None)
        req={}
        for sc in ['median_1.5','eight']:
            for n in ['Self','Fresh','Station','Flat','CReset','Reset']:
                r=lookup(sc,n)
                req[sc+'_'+n]=bool(r and r['passed']=='True')
        for n in ['clear','flat']:req['frozen_'+n]=float(lookup('frozen',n)['lo'])>0
        checks.append(dict(seed=s,all_passed=all(req.values()),**req))
        for n in ARMS:
            for k in [1,2,4,8]:
                if k not in steps(n):continue
                ref=next(r for r in curves if r['id']==key(s,n,k))
                ctr=next(r for r in curves if r['id']==key(s,'U',k))
                dif=np.array([float(ref[t])**2-float(ctr[t])**2 for t in TEST])
                same.append(dict(seed=s,arm=n,k=k,cm=ref['cm'],median=ref['median'],p90=ref['p90'],
                    other_minus_U_cm2=dif.mean(),gain_pct=100*dif.mean()/float(ref['cm'])**2,wins=int(sum(dif>0))))
    d=R/'summary';d.mkdir()
    for n,records in [('criteria',checks),('uncertainty',totals),('steps',same)]:tab(d/(n+'.csv'),records)
    write(d/'result.json',dict(links=links,script=sha(Path(__file__)),all_passed=all(r['all_passed'] for r in checks),utc=now()))
    seal(d);print(checks);print(totals)
if __name__=='__main__':run()
