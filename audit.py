from pathlib import Path
import json,time,subprocess,sys,csv,os
import numpy as np

def check():
    logs=[json.loads(l) for l in Path("logs/train.jsonl").read_text().splitlines()]
    assert all(x['left']==x['steps']//2 and all(b==12288 for b in x['left_per_batch']+x['right_per_batch']) for x in logs)
    epochs=[e['epoch'] for e in logs]
    assert epochs==[1]+list(range(10,epochs[-1]+1,10))
    for e in logs:assert e['control']==24*e['epoch']
    print("epochs, elapsed, return, clipping, max speeds & deviations")
    for e in logs:
        if e['epoch']%100==0 or e==logs[-1]:print(e['epoch'],round(e['seconds'],2),e['ret'],round(e['clip'],4),np.round(e['max'],6))
    return logs[-1]
if __name__=='__main__':check()
