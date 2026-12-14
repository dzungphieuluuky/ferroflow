#!/usr/bin/env python3
"""Preregistered PE-35 W7 experiment. See docs/w7-learning-protocol.md."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics as st
import subprocess
import time
from pathlib import Path

BUDGET = 1_000_000
SEEDS = (1, 2, 3, 4, 5)
MODES = ('default', 'gemm')
EPISODES = 30
EVAL_SEEDS = list(range(100001, 100031))
BATCH = 64 * 128
POINTS = [0] + [((m+BATCH-1)//BATCH)*BATCH for m in range(100000, BUDGET, 100000)] + [BUDGET]
MARGIN = 50.0
TARGET = 1000.0


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def parse(dest, seed, mode):
    log = dest/'stdout.txt'
    rows = [line.split(',') for line in log.read_text(errors='replace').splitlines() if line.startswith('W7_')]
    config = [r for r in rows if r[0]=='W7_CONFIG']
    assert config == [['W7_CONFIG',str(seed),str(BUDGET),'64','128','256','4','30',str(mode=='gemm').lower()]], config
    pts = [r for r in rows if r[0]=='W7_POINT']
    eps = [r for r in rows if r[0]=='W7_EP']
    done = [r for r in rows if r[0]=='W7_DONE']
    assert [int(p[1]) for p in pts]==POINTS, pts
    assert len(eps)==len(POINTS)*EPISODES, len(eps)
    assert len(done)==1 and done[0][1:3]==[str(BUDGET),str(len(POINTS))], done
    assert math.isfinite(float(done[0][3]))
    points = []
    for p in pts:
        steps = int(p[1])
        train_s,eval_s,checkpoint_s,mean,updates = map(float,p[2:])
        assert all(map(math.isfinite,[train_s,eval_s,checkpoint_s,mean,updates]))
        assert min(train_s,eval_s,checkpoint_s,updates)>=0 and updates.is_integer()
        ep = [r for r in eps if int(r[1])==steps]
        assert [int(r[2]) for r in ep]==EVAL_SEEDS
        assert all(int(r[3])==1000 and math.isfinite(float(r[4])) and r[5:]==['false','true'] for r in ep)
        returns = [float(r[4]) for r in ep]
        assert abs(st.mean(returns)-mean)<1e-7
        ckpt = dest/'checkpoints'/f'checkpoint-{steps}.bin'
        assert ckpt.stat().st_size>0
        points.append(dict(steps=steps,train_s=train_s,eval_s=eval_s,checkpoint_s=checkpoint_s,mean_return=mean,updates=int(updates),episode_returns=returns,checkpoint_sha256=sha(ckpt)))
    assert points[0]['train_s']==0 and points[0]['updates']==0
    assert all(a['train_s']<b['train_s'] and a['updates']<b['updates'] for a,b in zip(points,points[1:]))
    assert float(done[0][4])==points[-1]['updates']
    assert len(list((dest/'checkpoints').glob('checkpoint-*.bin')))==len(POINTS)
    auc = sum((b['steps']-a['steps'])*(a['mean_return']+b['mean_return'])/2 for a,b in zip(points,points[1:]))/BUDGET
    first_target = next((dict(steps=p['steps'],train_s=p['train_s']) for p in points if p['mean_return']>=TARGET),None)
    return dict(points=points,initial_return=points[0]['mean_return'],final_return=points[-1]['mean_return'],learning_gain=points[-1]['mean_return']-points[0]['mean_return'],normalized_auc=auc,train_transitions_per_s=BUDGET/points[-1]['train_s'],optimizer_updates=points[-1]['updates'],first_target=first_target,target_censored=first_target is None)


def bootstrap(values, statistic):
    rng = random.Random(35)
    samples = sorted(statistic(rng.choices(values,k=len(values))) for _ in range(20000))
    return [samples[500],samples[19499]]


def summarize(rows):
    if len(rows)!=10 or not all(r['valid'] for r in rows):
        return dict(verdict='INCOMPLETE_OR_INVALID',valid_runs=sum(r['valid'] for r in rows),total_runs=len(rows))
    lookup = {(r['seed'],r['mode']):r for r in rows}
    pairs = []
    for seed in SEEDS:
        a,b = [lookup[seed,m] for m in MODES]
        assert a['points'][0]['checkpoint_sha256']==b['points'][0]['checkpoint_sha256'], f'initial checkpoint mismatch seed {seed}'
        pairs.append(dict(seed=seed,baseline_return=a['final_return'],candidate_return=b['final_return'],return_difference=b['final_return']-a['final_return'],baseline_auc=a['normalized_auc'],candidate_auc=b['normalized_auc'],auc_difference=b['normalized_auc']-a['normalized_auc'],baseline_steps_per_s=a['train_transitions_per_s'],candidate_steps_per_s=b['train_transitions_per_s'],speedup=b['train_transitions_per_s']/a['train_transitions_per_s'],baseline_updates=a['optimizer_updates'],candidate_updates=b['optimizer_updates'],baseline_target=a['first_target'],candidate_target=b['first_target']))
    diffs = [p['return_difference'] for p in pairs]
    speeds = [p['speedup'] for p in pairs]
    ci = bootstrap(diffs,st.mean)
    gain = {m:st.median(lookup[s,m]['learning_gain'] for s in SEEDS) for m in MODES}
    learning = all(v>0 for v in gain.values())
    verdict = 'NONINFERIOR_SCREEN' if ci[0]>=-MARGIN and learning else 'INFERIOR_SCREEN' if ci[1]<-MARGIN else 'INCONCLUSIVE'
    return dict(verdict=verdict,pairs=pairs,mean_return_difference=st.mean(diffs),median_return_difference=st.median(diffs),return_difference_quartiles=st.quantiles(diffs,n=4,method='inclusive'),return_difference_ci95=ci,leave_one_seed_out_mean={str(p['seed']):st.mean(q['return_difference'] for q in pairs if q['seed']!=p['seed']) for p in pairs},noninferiority_margin=MARGIN,median_learning_gain=gain,positive_learning_both_arms=learning,median_auc_difference=st.median(p['auc_difference'] for p in pairs),median_speedup=st.median(speeds),speedup_ci95=bootstrap(speeds,st.median),release_claim=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-dir',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--mujoco-lib',required=True,type=Path)
    args=parser.parse_args()
    smoke=args.smoke_dir.resolve()
    root=Path.cwd()
    run=args.out.resolve()
    library=args.mujoco_lib.resolve()
    xml=root/'rust/assets/half_cheetah.xml'
    binary={m:smoke/'bin'/m for m in MODES}
    source_commit=(smoke/'commit.txt').read_text().strip()
    assert not git('status','--porcelain'),'dirty source tree'
    assert not git('diff',source_commit,'HEAD','--','rust','Cargo.toml','Cargo.lock'),'training source differs from smoke-validated build'
    subprocess.run(['sha256sum','-c',str(smoke/'input-hashes.txt')],check=True)
    smoke_data=json.loads((smoke/'summary.json').read_text())
    assert all(smoke_data[m]['exit_code']==0 and smoke_data[m]['points'][-1]['steps']==8320 for m in MODES)
    run.mkdir(parents=True,exist_ok=False)
    hashes={str(p):sha(p) for p in [*binary.values(),library,xml,root/'Cargo.lock',root/'docs/w7-learning-protocol.md',Path(__file__).resolve()]}
    env=dict(os.environ,MATMUL_NUM_THREADS='1')
    meta=dict(schema_version=1,git_sha=git('rev-parse','HEAD'),binary_source_sha=source_commit,hashes=hashes,platform=platform.platform(),rustc=subprocess.check_output(['rustc','-Vv'],text=True),lscpu=subprocess.check_output(['lscpu'],text=True),cpu_affinity=sorted(os.sched_getaffinity(0)),matmul_threads=1,ld_library_path=env.get('LD_LIBRARY_PATH'),start_epoch=time.time(),training_seeds=SEEDS,eval_seeds=EVAL_SEEDS,eval_points=POINTS,training_budget=BUDGET,margin=MARGIN,target=TARGET,order='AB/BA alternating by seed; sequential processes')
    for m in MODES:
        linked=subprocess.check_output(['ldd',str(binary[m])],text=True,env=env)
        (run/f'ldd-{m}.txt').write_text(linked)
        assert str(library) in linked,linked
    write(run/'manifest.json',meta)
    print('ARTIFACTS='+str(run),flush=True)
    rows=[]
    for seed in SEEDS:
        for mode in (MODES if seed%2 else MODES[::-1]):
            dest=run/f'seed-{seed}-{mode}'
            dest.mkdir()
            cmd=[str(binary[mode]),str(seed),str(xml),str(dest/'checkpoints')]
            row=dict(seed=seed,mode=mode,command=cmd,valid=False)
            print('RUN_START',seed,mode,flush=True)
            t=time.monotonic()
            try:
                assert all(sha(Path(p))==h for p,h in hashes.items()),'input changed'
                with (dest/'stdout.txt').open('w',buffering=1) as log:
                    with subprocess.Popen(cmd,cwd=dest,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=1) as proc:
                        for line in proc.stdout:
                            log.write(line)
                            if line.startswith(('W7_CONFIG','W7_POINT','W7_DONE','iter ')):
                                print(f'[{seed}/{mode}] {line.rstrip()}',flush=True)
                        row['exit_code']=proc.wait()
                row['wall_s']=time.monotonic()-t
                row['log_sha256']=sha(dest/'stdout.txt')
                assert row['exit_code']==0,f'process exited {row["exit_code"]}'
                row.update(parse(dest,seed,mode))
                row['valid']=True
            except Exception as exc:
                row['error']=repr(exc)
                print('RUN_INVALID',seed,mode,row['error'],flush=True)
            write(dest/'result.json',row)
            rows.append(row)
            with (run/'results.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            if row['valid']:
                print('RUN_VALID',seed,mode,'final_return',row['final_return'],'steps_per_s',row['train_transitions_per_s'],flush=True)
    assert all(sha(Path(p))==h for p,h in hashes.items()),'input changed during experiment'
    summary=summarize(rows)
    write(run/'summary.json',summary)
    print('W7_SUMMARY',json.dumps(summary),flush=True)
    return int(summary['verdict']=='INCOMPLETE_OR_INVALID')


if __name__=='__main__':
    raise SystemExit(main())
