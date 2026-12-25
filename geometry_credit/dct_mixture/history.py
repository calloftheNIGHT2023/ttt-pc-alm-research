from common import *
from metrics import draws
import csv
def main():
    a=DIR/'evidence'/'audit'
    src=sha(a/'rows.npz')
    assert src==get(a/'manifest.json')['sha']['rows.npz']
    ix=draws()
    with np.load(a/'rows.npz') as z:rows=dict(z)
    def getrow(arm,suffix=''):
        return .5*(rows[f'{arm}_{seed}_flat'+suffix]+rows[f'{arm}_{seed}_pulse'+suffix])
    table=[]
    for seed in SEEDS:
        share=getrow('Full','_Shared');reset=getrow('Full','_Reset')
        s=getrow('Shared');d=getrow('Dynamic')
        n=s[:,0]
        den=n[ix].sum(1)
        for name,v in [('ResetMinusShared_U',reset[:,4]-share[:,4]),('ResetMinusShared_End',reset[:,6]-share[:,6]),
                       ('ResetMinusShared_Final',reset[:,1]-share[:,1]),('DynamicMinusShared_End',d[:,6]-s[:,6]),
                       ('DynamicMinusShared_TimeGain',(d[:,6]-d[:,1])-(s[:,6]-s[:,1]))]:
            t=np.concatenate([v[part].sum(1) for part in np.array_split(ix,40)])/den
            row=[seed,name,float(v.sum()/n.sum()),*np.percentile(t,[2.5,97.5])]
            print(seed,name,np.round(row[2:],6))
            table.append(row)
    d=OUT/'history'
    d.mkdir(exist_ok=False)
    write(d/'freeze.json',dict(rows=src,source={f:sha(DIR/f) for f in ['history.py','HISTORY.md']}))
    with (d/'summary.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['seed','contrast','mean','lower','upper']);w.writerows(table)
    seal(d)
if __name__=='__main__':main()
