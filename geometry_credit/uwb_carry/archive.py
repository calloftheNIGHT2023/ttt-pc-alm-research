"""Export compact evidence and perform a read-only inventory check on rerun."""
import hashlib,json,os
from pathlib import Path
D=Path(__file__).resolve().parent
R=Path(os.environ.get('CARRY_DIR',D.parents[1]/'results'/'uwb_carry_20261221'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_bytes())
def export():
    root=D/'evidence'
    stages={};records={}
    for name in 'freeze build pre train scalar plan inputs times pred score diagnostic audit rank'.split():
        folder=R/name
        m=folder/'manifest.json'
        rec=obj(m)
        assert rec['sha']=={p.name:digest(p) for p in folder.iterdir() if p.is_file() and p!=m}
        stages[name]=digest(m)
        for p in folder.iterdir():
            if p==m or p.suffix not in ['.json','.csv']:continue
            records[name+'_'+p.name]=p
    for n,h in obj(R/'freeze/record.json')['source'].items():assert digest(D/n)==h
    for n,h in obj(R/'audit/check.json')['links'].items():assert stages[n]==h
    for rel,k,part in [('audit/check','code','audit_carry.py'),('scalar/repair','code','lm_repair.py'),
        ('rank/rank','script','rank_check.py'),('rank/rank','spec','RANK.md'),('score/summary','code','score.py'),
        ('diagnostic/verify','script','attribution.py'),('diagnostic/verify','spec','ATTRIBUTION.md')]:
        assert obj(R/(rel+'.json'))[k]==digest(D/part)
    info=dict(stages=stages,evidence={k:digest(p) for k,p in records.items()})
    if not root.exists():
        root.mkdir()
        for n,p in records.items():
            with (root/n).open('xb') as f:f.write(p.read_bytes())
        with (root/'chain.json').open('x') as f:json.dump(info,f,indent=1)
    assert obj(root/'chain.json')==info
    for n,p in records.items():assert digest(root/n)==digest(p)
    print(len(stages),'sealed stages,',len(records),'exports,',digest(root/'chain.json'))
if __name__=='__main__':export()
