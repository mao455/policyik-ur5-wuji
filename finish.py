"""Complete the single held-out evaluation after the trainer and its validations exit."""
from pathlib import Path
from stage import run,A
import json,time,subprocess
def finish():
    assert not (A/'test.npz').exists() and not (A/'frozen.json').exists()
    assert 'best ' in Path('logs/late.log').read_text().splitlines()[-1]
    run(['./py','stage.py','freeze'],'freeze')
    k=json.loads((A/'frozen.json').read_text())['epoch']
    run(['./py','examples.py'],'examples')
    run(['./py','report.py'],'report')
    run(['./py','plot.py'],'plot')
    run(['./py','replay.py'],'replay')
    run(['./py','controller.py','artifacts/best.pt',f'artifacts/val{k}.npz'],'parity')
if __name__=='__main__':finish()
