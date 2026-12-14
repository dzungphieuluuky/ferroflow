"""Exact-trajectory CPU optimization screen; not formal release acceptance."""
import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from w7_paired import parse, sha, write, git


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    a=p.parse_args()
    out=a.out.resolve();original=a.original.resolve();root=Path.cwd()
    binaries={'reference':a.reference.resolve(),'exact':a.candidate.resolve()}
    xml=root/'rust/assets/half_cheetah.xml'
    lib=Path(os.environ['MUJOCO_DYNAMIC_LINK_DIR'])/'libmujoco.so.3.17.0'
    assert not git('status','--porcelain')
    hashes={str(x):sha(x) for x in [*binaries.values(),xml,lib,root/'Cargo.lock',Path(__file__).resolve(),root/'docs/w7-exact-cpu.md']}
    out.mkdir(parents=True,exist_ok=False)
    write(out/'manifest.json',dict(commit=git('rev-parse','HEAD'),hashes=hashes,screening=True,seeds=[1,4],target_speedup=1.20,order=['1/reference','1/exact','4/exact','4/reference']))
    rows=[]
    for seed,modes in [(1,['reference','exact']),(4,['exact','reference'])]:
        old=json.loads((original/f'seed-{seed}-default'/'result.json').read_text())
        for mode in modes:
            assert all(sha(Path(x))==h for x,h in hashes.items())
            dest=out/f'seed-{seed}-{mode}';dest.mkdir()
            cmd=[str(binaries[mode]),str(seed),str(xml),str(dest/'checkpoints')]
            print('EXACT_START',seed,mode,flush=True)
            start=time.monotonic()
            with (dest/'stdout.txt').open('w') as log:
                with subprocess.Popen(cmd,cwd=dest,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        if line.startswith(('W7_POINT','W7_DONE')):print(seed,mode,line.rstrip(),flush=True)
                    code=proc.wait()
            assert code==0,(seed,mode,code)
            r=parse(dest,seed,'default')
            r.update(seed=seed,mode=mode,wall_s=time.monotonic()-start,command=cmd,log_sha256=sha(dest/'stdout.txt'))
            r['historical_checkpoint_match']=[x['checkpoint_sha256']==y['checkpoint_sha256'] for x,y in zip(old['points'],r['points'])]
            r['historical_episode_match']=[x['episode_returns']==y['episode_returns'] for x,y in zip(old['points'],r['points'])]
            write(dest/'result.json',r);rows.append(r);write(out/'results.json',rows)
            print('EXACT_VALID',seed,mode,r['final_return'],r['train_transitions_per_s'],r['historical_checkpoint_match'],r['historical_episode_match'],flush=True)
    pairs=[]
    for seed in [1,4]:
        group={r['mode']:r for r in rows if r['seed']==seed}
        ref,exact=group['reference'],group['exact']
        same=[x['checkpoint_sha256']==y['checkpoint_sha256'] and x['episode_returns']==y['episode_returns'] for x,y in zip(ref['points'],exact['points'])]
        pairs.append(dict(seed=seed,reference_return=ref['final_return'],candidate_return=exact['final_return'],reference_steps_per_s=ref['train_transitions_per_s'],candidate_steps_per_s=exact['train_transitions_per_s'],speedup=exact['train_transitions_per_s']/ref['train_transitions_per_s'],pair_bitwise=all(same),historical_bitwise=all(ref['historical_checkpoint_match']+exact['historical_checkpoint_match']+ref['historical_episode_match']+exact['historical_episode_match']),first_divergence=next((x['steps'] for x,ok in zip(ref['points'],same) if not ok),None)))
    median=statistics.median(p['speedup'] for p in pairs)
    exact=all(p['pair_bitwise'] and p['historical_bitwise'] for p in pairs)
    summary=dict(pairs=pairs,median_speedup=median,bitwise_parity=exact,screen_pass=exact and median>=1.20,release_claim=False)
    write(out/'summary.json',summary)
    print('EXACT_SUMMARY',json.dumps(summary),flush=True)
    return int(not exact)

if __name__=='__main__':
    raise SystemExit(main())
