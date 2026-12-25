"""No model selection. Evaluate preregistered criteria and tag strata from sealed outputs."""
from curve import *
import csv
def readrows(folder,f):
    with (R/folder/(f+'.csv')).open() as g:return list(csv.DictReader(g))
def run():
    guard();linked={f:verify(R/f) for f in ['score','audit','diagnostic']}
    paired=readrows('score','paired')
    inter=readrows('score','interaction')
    parts=readrows('diagnostic','parts')
    dep=readrows('score','deployed')
    prefix=readrows('score','curves')
    rows=[];totals=[]
    for s in SEEDS:
        sd=str(s)
        p=[r for r in parts if r['seed']==sd]
        assert len(p)==8
        def rms(field):return np.sqrt(np.mean([float(r[field])**2 for r in p]))
        def passed(name,scope):
            r=next((x for x in paired if x['scope']==scope and x['seed']==sd and x['ref']==name),None)
            return bool(r and r['passed']=='True')
        requirements={n:passed(n,'median_1.5') for n in ['CReset','CSelf','CSnap','Reset','Self','CRaw']}
        requirements['clear']=float(next(r for r in paired if r['scope']=='frozen' and r['ref']=='clear' and r['seed']==sd)['lo'])>0
        requirements['interaction']=float(next(r for r in inter if r['seed']==sd)['lo'])>0
        requirements['curve']=bool(rms('corrected_cm')<rms('raw_cm'))
        totals.append(dict(seed=s,success=all(requirements.values()),**requirements,
              raw_cm=rms('raw_cm'),corrected_cm=rms('corrected_cm'),curvature_gain_pct=100*(1-(rms('corrected_cm')/rms('raw_cm'))**2),
              history_uncompensated_cm=rms('past_raw_cm'),history_compensated_cm=rms('past_corrected_cm'),
              current_err_cm=rms('current_err_cm'),history_err_cm=rms('history_err_cm'),action_cm=rms('step_cm'),
              improved_routes=sum(np.mean([float(r[t]) for r in p])>0 for t in TEST)))
        for r in dep:
            if r['seed']!=sd or not r['id']:continue
            row=next(x for x in prefix if x['id']==r['id'])
            err=np.array([float(row[n])**2 for n in TEST])
            rows.append(dict(**r,tag2_cm=np.sqrt(err[:6].mean()),tag1_cm=np.sqrt(err[6:].mean())))
    d=R/'summary';d.mkdir()
    tab(d/'criteria.csv',totals);tab(d/'strata.csv',rows)
    write(d/'result.json',dict(links=linked,script=sha(Path(__file__)),all_passed=all(x['success'] for x in totals),utc=now()))
    seal(d)
    for r in totals:print(r)
if __name__=='__main__':run()
