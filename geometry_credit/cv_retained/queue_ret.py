import sys,os,time,subprocess,psutil
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path(os.environ.get('RETAINED_ROOT',here.parents[1]/'results'/'cv_retained_20261218'))
def run(todo):
    running={}
    errors=[]
    while running or todo:
        for name,(p,f) in list(running.items()):
            if p.poll() is None:continue
            f.close()
            del running[name]
            print(name,'exit',p.returncode,flush=True)
            if p.returncode:errors.append(name)
        if todo and len(running)<6 and psutil.virtual_memory().available>2.6e9:
            name=todo.pop(0)
            f=(root/(name+'.log')).open('x')
            p=subprocess.Popen([sys.executable,'-B','-u',str(here/'fit_ret.py'),name],stdout=f,stderr=subprocess.STDOUT)
            running[name]=(p,f)
            print(name,p.pid,flush=True)
            time.sleep(1.)
        elif todo and not running:raise RuntimeError('memory')
        else:time.sleep(2.)
    if errors:raise RuntimeError(errors)
if __name__=='__main__':run(['Full','Reset','Observer','Direct','Linear','Weighted','ClosedRead','Kernel','Closed'])
