from stage import validate,A
from pathlib import Path
from policyik_sim.metrics import select
import sys
for k in map(int,sys.argv[1:]):
    if (A/f'actor{k}.pt').exists():validate(k)
select(False)
