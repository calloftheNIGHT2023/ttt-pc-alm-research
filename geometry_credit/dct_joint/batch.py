from settings import *
import subprocess,psutil
def main(stage):
    jobs={};todo=ALL.copy();failed=[]
    while todo or jobs:
        for arm,(p,f) in list(jobs.items()):
            if p.poll() is None:continue
            f.close();del jobs[arm]
            print(stage,arm,p.returncode,flush=True)
            if p.returncode:failed.append(arm)
        if todo and len(jobs)<2 and psutil.virtual_memory().available>(1.95e9 if jobs else 1.3e9):
            arm=todo.pop(0)
            if (OUT/(arm if stage=='train' else 'test_'+arm)).exists():
                verify(OUT/(arm if stage=='train' else 'test_'+arm));continue
            f=(OUT/(stage+'_'+arm+'.log')).open('x')
            args=['train.py',arm] if stage=='train' else ['evaluate.py','test',arm]
            p=subprocess.Popen([sys.executable,'-B','-u',*args],cwd=DIR,stdout=f,stderr=subprocess.STDOUT)
            jobs[arm]=(p,f)
        elif not jobs and todo:raise RuntimeError('low RAM')
        else:time.sleep(.5)
    assert not failed,failed
if __name__=='__main__':main(sys.argv[1])
