from common import *
from metrics import summarize,draws,FIELDS
import csv
def aggregate(rows):
    res={}
    for arm in ALL:
        for f in ['']+forks(arm):
            name=arm+('To'+f if f else '')
            for seed in SEEDS:
                for init in modes(arm):
                    k=f'{arm}_{seed}_{init}'+('_'+f if f else '')
                    res[name,seed,init]=rows[k]
                res[name,seed,'avg']=np.mean([res[name,seed,z] for z in modes(arm)],axis=0)
            res[name,'avg','avg']=np.mean([res[name,seed,'avg'] for seed in SEEDS],axis=0)
    return res
def main():
    verify(OUT/'audit')
    a=get(OUT/'audit'/'summary.json')
    s=get(OUT/'selection'/'lock.json')
    assert a['fields']==FIELDS
    with np.load(OUT/'audit'/'rows.npz') as v:rows=dict(v)
    agg=aggregate(rows)
    dest=OUT/'reports'
    dest.mkdir(exist_ok=False)
    def table(n,items):
        with (dest/(n+'.csv')).open('x',newline='') as f:
            w=csv.writer(f);w.writerows(items)
    table('metrics',[['arm','seed','init']+FIELDS]+[[*k,*summarize(v).values()] for k,v in agg.items()])
    table('pair',[['comparison','estimate','lower','upper']]+[[k,*v] for k,v in a['comparisons'].items()])
    table('selected',[['model','validation','bits_per_symbol','total_code_bits','ms']]+[[v,s['records'][v]['loss'],a['means'][v]['bits'],a['coding'][v],a['ms'][v]] for v in s['win'].values()])
    budget=[]
    for arm in ALL:
        train=(OUT/arm) if arm in TRAIN else PRE/arm.removeprefix('Old')
        hist=list(map(json.loads,(train/'steps.jsonl').read_bytes().splitlines()))
        keys=[n for _,_,n in names(arm)]
        budget.append([arm,len(hist),sum(h['norm']>1 for h in hist),max(h['norm'] for h in hist),sum(h['time'] for h in hist)/len(keys),np.mean([a['ms'][k] for k in keys])])
    table('budget',[['arm','updates','grad_over_1','grad_max','train_sec','inference_ms']]+budget)
    write(dest/'parent.json',dict(parent=verify(OUT/'audit'),script=sha(DIR/'summarize.py')))
    seal(dest)
    for (arm,seed,init),r in agg.items():
        if seed=='avg':
            v=summarize(r)
            print(arm,*[round(v[k],5) for k in ['U','eq','p4','p100','bits','err','beta','collapse25','collapse100']])
if __name__=='__main__':main()
