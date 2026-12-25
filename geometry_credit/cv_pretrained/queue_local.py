"""Bounded local CPU launcher. No downloads, no restarting occupied stages."""
import sys,subprocess,os,time,json,psutil
from pathlib import Path
root=Path(os.environ['PC_VISION_ROOT'])
here=Path(__file__).resolve().parent
def queue(cmds,limit):
    pending=list(cmds)
    active={}
    failed=[]
    while pending or active:
        for name,(job,fd) in list(active.items()):
            if job.poll() is None:continue
            fd.close()
            print(name,'exit',job.returncode,flush=True)
            if job.returncode:failed.append(name)
            del active[name]
        if pending and len(active)<limit and psutil.virtual_memory().available>2.7e9:
            name,prog,args=pending.pop(0)
            assert not (root/name).exists()
            fd=(root/(name+'.log')).open('x')
            job=subprocess.Popen([sys.executable,'-B','-u',str(here/prog),*args],stdout=fd,stderr=subprocess.STDOUT)
            active[name]=(job,fd)
            print(name,job.pid,flush=True)
            time.sleep(2)
        elif not active and pending:raise RuntimeError('low available RAM')
        else:time.sleep(2)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':
    if sys.argv[1]=='train':
        queue([(g+'_'+m,'fit_vision.py',[g,m]) for m in ['Full','Reset','Ridge'] for g in ['raw','white']],6)
    elif sys.argv[1]=='validate':
        queue([('dev_'+g+'_'+m,'vision_eval.py',['dev',g,m]) for m in ['Full','Reset','Ridge'] for g in ['raw','white']],6)
    elif sys.argv[1]=='predict':
        queue([('pred_'+g,'vision_eval.py',['predict',g]) for g in ['raw','white']],2)
