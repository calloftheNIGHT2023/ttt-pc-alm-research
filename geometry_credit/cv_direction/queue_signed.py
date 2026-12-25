from pathlib import Path
import sys,os,subprocess,psutil,time
here=Path(__file__).resolve().parent
root=Path(os.environ.get('SIGNED_ROOT',here.parents[1]/'results'/'cv_direction_20261218'))
arms=['Full','Reset','Zero','Direct']
def run(todo,limit):
    running={}
    failures=[]
    while todo or running:
        for name,(p,fd) in list(running.items()):
            if p.poll() is None:continue
            fd.close()
            if p.returncode:failures.append(name)
            print(name,'exit',p.returncode,flush=True)
            del running[name]
        if todo and len(running)<limit and psutil.virtual_memory().available>2.5e9:
            name,prog,args=todo.pop(0)
            assert not (root/name).exists()
            fd=(root/(name+'.log')).open('x')
            p=subprocess.Popen([sys.executable,'-B','-u',str(here/prog),*args],stdout=fd,stderr=subprocess.STDOUT)
            print(name,p.pid,flush=True)
            running[name]=p,fd
            time.sleep(1)
        elif todo and not running:raise RuntimeError('insufficient available RAM')
        else:time.sleep(2)
    if failures:raise RuntimeError(failures)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='train':run([(g+'_'+a,'fit.py',[g,a]) for g in ['raw','white'] for a in arms],6)
    elif mode=='dev':run([('valid_'+g+'_'+a,'evaluate.py',['dev',g,a]) for g in ['raw','white'] for a in arms],6)
    elif mode=='test':run([('pred_'+g,'evaluate.py',['test',g]) for g in ['raw','white']],2)
