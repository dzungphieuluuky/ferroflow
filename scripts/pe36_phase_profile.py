#!/usr/bin/env python3
"""Fixed-work diagnostic. Not an independent paired benchmark or learning gate."""
import json
import math
import subprocess
import sys
from pathlib import Path

PHASES = ('sample', 'critic', 'old_cfm', 'update', 'boundary_sync')

def main():
    binary = Path(sys.argv[1]).resolve(strict=True)
    root = Path(sys.argv[2]).resolve(strict=True)
    cases = [(mode, lanes, 'fenced') for lanes in (16, 64) for mode in ('native', 'flex', 'wgpu')]
    cases.append(('wgpu', 64, 'unfenced'))
    results = []
    for mode, lanes, fence in cases:
        name = f'{mode}-{lanes}-{fence}'
        path = root / name
        path.mkdir(exist_ok=False)
        command = [str(binary), mode, str(lanes), fence]
        (path/'command.json').write_text(json.dumps(command)+'\n')
        print('PROFILE_START', name, flush=True)
        with (path/'stdout.txt').open('w') as out:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
        lines = (path/'stdout.txt').read_text().splitlines()
        config = [x for x in lines if x.startswith('PE36_CONFIG,')]
        assert len(config) == 1
        assert config[0].split(',')[1:] == [mode, str(lanes), str(fence == 'fenced').lower(), '42', str(lanes*64*4), '64', '256', '2', '8', '10', '64'], config
        points = []
        for line in lines:
            if not line.startswith('PE36_POINT,'):
                continue
            fields = line.split(',')[1:]
            assert len(fields) == 16, fields
            steps, updates, transitions, delta_updates = map(int, fields[:4])
            wall, avg = map(float, fields[4:6])
            p = {key: {'calls': int(fields[6+i*2]), 'seconds': float(fields[7+i*2])} for i, key in enumerate(PHASES)}
            assert transitions == lanes*64 and delta_updates == 2*math.ceil(transitions/256)
            assert p['sample']['calls'] == 64 and p['update']['calls'] == delta_updates
            assert p['old_cfm']['calls'] > 0 and p['critic']['calls'] > 0
            assert p['boundary_sync']['calls'] >= 1
            assert wall > 0 and math.isfinite(avg) and all(math.isfinite(v['seconds']) and v['seconds'] >= 0 for v in p.values())
            points.append(dict(steps=steps,updates=updates,transitions=transitions,delta_updates=delta_updates,wall_s=wall,average_return=avg,phases=p))
        assert len(points) == 4
        assert [p['steps'] for p in points] == [lanes*64*i for i in range(1,5)]
        done = [x.split(',') for x in lines if x.startswith('PE36_DONE,')]
        assert len(done) == 1 and int(done[0][1]) == points[-1]['steps'] and int(done[0][2]) == points[-1]['updates']
        assert all(math.isfinite(float(x)) for x in done[0][3:])
        steady = points[1:]
        wall = sum(p['wall_s'] for p in steady)
        transitions = sum(p['transitions'] for p in steady)
        phases = {key: sum(p['phases'][key]['seconds'] for p in steady) for key in PHASES}
        result = dict(mode=mode,lanes=lanes,fence=fence,seed=42,measured_transitions=transitions,measured_seconds=wall,transitions_per_s=transitions/wall,phase_seconds=phases,phase_percent={k:100*v/wall for k,v in phases.items()},other_percent=100*(wall-sum(phases.values()))/wall,points=points)
        results.append(result)
        (path/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        (root/'partial.json').write_text(json.dumps(results,indent=2)+'\n')
        print('PROFILE_RESULT',json.dumps({k:v for k,v in result.items() if k!='points'}),flush=True)
    summary = dict(workload='diagnostic FPO++ Pendulum',warmup_rollouts=1,measured_rollouts=3,independent_processes_per_case=1,release_claim=False,learning_gate=False,results=results)
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('PROFILE_COMPLETE', len(results), flush=True)

if __name__ == '__main__':
    main()
