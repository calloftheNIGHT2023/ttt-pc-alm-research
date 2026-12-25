"""Memory-conscious test runner. Never start a second worker or overwrite a stage."""
from common import *
import psutil,subprocess
def run():
    for a in ALL:
        if (OUT/('test_'+a)).exists():
            verify(OUT/('test_'+a))
            continue
        for _ in range(120):
            if psutil.virtual_memory().available>1.25e9:break
            time.sleep(2)
        else:raise RuntimeError('Insufficient RAM for one process')
        print(a,psutil.virtual_memory().available,flush=True)
        with (OUT/('test_'+a+'.log')).open('x') as f:
            subprocess.run([sys.executable,'-B','-u','infer.py','test',a],cwd=DIR,stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':run()
