"""Resource samples for this experiment. Independent GPU users remain untouched."""
import subprocess,os,time,csv,sys
from pathlib import Path
while True:
    data=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits']).decode()
    rows=[]
    for row in data.splitlines():
        pid,memory=map(int,row.split(','))
        try:
            local=Path(f'/proc/{pid}/cwd').resolve()==Path.cwd()
        except OSError:local=False
        rows.append([time.time(),pid,memory,int(local)])
    with open('logs/processes.csv','a') as file:csv.writer(file).writerows(rows)
    if Path('artifacts/frozen.json').exists():break
    time.sleep(5)
