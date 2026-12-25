"""Publish only compact metrics and evidence links, leaving heavy tensors and original outputs in place."""
from pathlib import Path
import hashlib, sys, json, csv, shutil
def read(f):return json.loads(f.read_bytes())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main(o):
    root=Path(__file__).resolve().parent/'evidence'
    files=['preflight/passed.json','preflight/manifest.json','select/summary.json','select/lock.json',
           'select/audit.json','confirm/manifest.json','confirm/selection_hash.json','confirm/summary.json',
           'confirm/audit.json','confirm/interval_check.json','confirm/paired.npz','precision/audit.json',
           'precision/manifest.json','precision/deltas_101301.npz','precision/deltas_101302.npz','readout/summary.json']
    checks={p:digest(o/p) for p in files}
    summary=read(o/'confirm/summary.json')
    assert read(o/'confirm/audit.json')['hashes']['summary.json']==checks['confirm/summary.json']
    assert read(o/'confirm/interval_check.json')['hash']==checks['confirm/summary.json']
    assert read(o/'confirm/selection_hash.json')['sha256']==checks['select/lock.json']
    assert read(o/'select/lock.json')['locked_utc']<read(o/'confirm/selection_hash.json')['before_test']
    for phase in ('preflight','select','confirm','precision'):
        assert read(o/phase/'status.json')['stage']=='completed'
    root.mkdir(exist_ok=False)
    for f in files:
        p=root/f
        p.parent.mkdir(exist_ok=True)
        shutil.copyfile(o/f,p)
        assert digest(p)==checks[f]
    with (root/'comparison.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['snapshot','support','family','mode_schedule','selected_fixed','selected_dynamic','NMSE',
                         'delta_vs_full_mu','lo95','hi95','lo_family','hi_family','paired_win_rate_full','median_ms_batch8',
                         'R1','R8','t2','t10','t30','single_chain_average','mean_support_mse','alternative_readout'])
        for key,methods in sorted(summary['means'].items()):
            group=summary['contrasts'][key]
            choice=summary['choices'][key]
            compare={'reset-mu':'same','reset-'+choice['fixed']:'fixed','reset-'+choice['dynamic']:'dynamic','off-mu':'off'}
            for tag,m in methods.items():
                c=group[compare[tag]]['s100'] if tag in compare else None
                values=[c['mean'],*c['ci95'],*c['family'],c['win']] if c else ['']*6
                writer.writerow([*key.split('/'),tag,choice['fixed'],choice['dynamic'],m['s100'],*values,
                                 group['median_batch_ms'][tag],*[m[x] for x in ('r1','r8','s2','s10','s30','single_mean','rss_mean','alternative')]])
    checks['comparison.csv']=digest(root/'comparison.csv')
    (root/'sha256.json').write_text(json.dumps(checks,indent=1),encoding='utf-8')
    print(len(files),'evidence files exported, plus comparison.csv')
if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))
