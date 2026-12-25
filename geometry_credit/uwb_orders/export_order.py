from core_order import *
def run():
    guard()
    paths=['freeze/plan.json','pre/checks.json','train/history.json','plan/dev.json','inputs/config.json','times/lock.json','pred/record.json',
           'score/summary.json','score/curves.csv','score/deployed.csv','score/contrasts.csv','score/probes.csv','verify/checks.json']
    stages={n:verify(R/n) for n in ['freeze','pre','train','plan','inputs','times','pred','score','verify']}
    checks=get(R/'verify/checks.json')
    assert checks['hashes']=={k:v for k,v in stages.items() if k!='verify'}
    for f,h in [('check_order.py',checks['script']),('bench_order.py',get(R/'plan/dev.json')['script']),('score_order.py',get(R/'score/summary.json')['script'])]:
        assert sha(H/f)==h
    data={n.replace('/','_'):(R/n).read_bytes() for n in paths}
    d=H/'evidence'
    if not d.exists():
        d.mkdir()
        for f,v in data.items():
            with (d/f).open('xb') as g:g.write(v)
        write(d/'chain.json',dict(stages=stages,export=sha(Path(__file__))))
        seal(d)
    assert get(d/'chain.json')==dict(stages=stages,export=sha(Path(__file__)))
    for f,v in data.items():assert (d/f).read_bytes()==v
    print(verify(d))
if __name__=='__main__':run()
