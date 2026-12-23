"""Post-run checks. The frozen policy never imports these comparisons."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .geometry import distances, grasp, view
from .planner import config

root = Path('outputs/p4')
main = root / 'main01'


def rows(file):
    with file.open() as source:
        return list(csv.DictReader(source))


def hand_comparison():
    historical = np.loadtxt(root / 'table_replay.csv', delimiter=',')
    with (root / 'hand_delta.csv').open('w') as out:
        writer = csv.writer(out)
        writer.writerow(['side', 'phase', 'axis', 'historical_rad',
                         'reconstruction_rad', 'difference_rad'])
        for side, label in enumerate(('right', 'left')):
            neutral, opened, closed, _, _ = grasp(side, 1, 1)
            for i, (name, arr) in enumerate(zip('hab', (neutral, opened, closed))):
                before = historical[:, 3*side+i]
                print(label, name, 'max change rad', abs(arr-before).max())
                for j, (x, y) in enumerate(zip(before, arr)):
                    axis = f'finger{j//4+1}_joint{j%4+1}'
                    writer.writerow([label, name, axis, x, y, y-x])
            k, up = view(side, 0)
            print('B index clearance mm', distances(side, 2, opened[4:8], k, up))
            assert config(side, 0, 1) is None


def paired_checks():
    lock = json.loads((root/'main.lock.json').read_text())
    cells = lock['cells'].split(',')
    cases = rows(main/'cases.csv')
    by_name = {r['case']: r for r in cases}
    expected = {f'{j:03d}_{cell}' for j in range(2*lock['count']) for cell in cells}
    assert len(cases) == len(expected) and set(by_name) == expected
    for j in range(2*lock['count']):
        run = [by_name[f'{j:03d}_{cell}'] for cell in cells]
        assert all(int(r['family']) == j//2 and int(r['side']) == j%2 for r in run)
        for field in ('rgb_hash', 'q0', 'estimate', 'transfer'):
            assert len({r[field] for r in run}) == 1
        for geo in ('AB', 'CDE'):
            assert len({r['yaw'] for r in run if r['group'] in geo}) == 1
    pairs = rows(main/'prefixes.csv')
    assert len(pairs) == 13*2*lock['count']
    assert all(r['initial_rgb_equal']=='True' and float(r['q0_diff'])==0 and
               float(r['estimate_diff'] or 0)==0 for r in pairs)
    results = []
    for r in pairs:
        a, b = by_name[r['ref']], by_name[r['other']]
        if a['group'] != b['group'] or not b['trial'] or a['trial']:
            continue
        results.append(dict(family=a['family'], side=a['side'], transfer=a['transfer'],
                            ref=a['case'], other=b['case'], first_command_change=r['first'],
                            q_prefix_max_rad=r['q_before_max'], reason_before=a['reason'],
                            reason_after=b['reason'], ticks_before=a['ticks'], ticks_after=b['ticks'],
                            first_trial=b['trial'], departed=b['departed'], stable=b['stable']))
    print('new trials', len(results), Counter(r['departed'] for r in results))
    if results:
        with (main/'extra_trials.csv').open('w') as out:
            writer = csv.DictWriter(out, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
    for phase in ('pilot01', 'pilot02', 'pilot03', 'main01'):
        data=[json.loads(x) for x in (root/phase/'results.jsonl').read_text().splitlines()]
        print(phase, len(data), sum(x['ticks'] for x in data), 'stable',
              sum(x['stable'] for x in data), 'unsafe', sum(x['unsafe'] for x in data))
    print('terminal reasons', Counter(r['reason'] for r in cases))
    print('successful', [(r['case'], r['yaw'], r['ticks']) for r in cases if r['stable']=='True'])


if __name__ == '__main__':
    hand_comparison()
    paired_checks()
