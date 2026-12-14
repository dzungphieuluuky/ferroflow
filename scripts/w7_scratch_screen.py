"""Three-way exact trajectory screen for PPO scratch reuse."""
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
    p.add_argument('--bin-dir',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();original=a.original.resolve();root=Path.cwd()
    modes=['reference','exact','scratch'];bins={m:a.bin_dir.resolve()/m for m in modes}
    xml=root/'rust/assets/half_cheetah.xml';lib=Path(os.environ['MUJOCO_DYNAMIC_LINK_DIR'])/'libmujoco.so.3.17.0'
    assert not git('status','--porcelain')
    hashes={str(x):sha(x) for x in [*bins.values(),xml,lib,root/'Cargo.lock',Path(__file__).resolve(),root/'docs/w7-ppo-scratch.md']}
    out.mkdir(parents=True,exist_ok=False)
    write(out/'manifest.json',dict(commit=git('rev-parse','HEAD'),hashes=hashes,seeds=[1,4],screening=True,order={1:modes,4:modes[::-1]},features={'reference':'mujoco','exact':'mujoco,exact-cpu','scratch':'mujoco,exact-cpu,ppo-scratch'},target_speedup=1.2))
    rows=[]
    for seed,order in [(1,modes),(4,modes[::-1])]:
        old=json.loads((original/f'seed-{seed}-default'/'result.json').read_text())
        for mode in order:
            assert all(sha(Path(x))==h for x,h in hashes.items())
            dest=out/f'seed-{seed}-{mode}';dest.mkdir()
            cmd=[str(bins[mode]),str(seed),str(xml),str(dest/'checkpoints')]
            print('SCRATCH_START',seed,mode,flush=True);start=time.monotonic()
            with (dest/'stdout.txt').open('w') as log:
                with subprocess.Popen(cmd,cwd=dest,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        if line.startswith(('W7_POINT','W7_DONE')):print(seed,mode,line.rstrip(),flush=True)
                    code=proc.wait()
            assert code==0,(seed,mode,code)
            r=parse(dest,seed,'default')
            matches=[x['checkpoint_sha256']==y['checkpoint_sha256'] and x['episode_returns']==y['episode_returns'] for x,y in zip(old['points'],r['points'])]
            r.update(seed=seed,mode=mode,wall_s=time.monotonic()-start,command=cmd,log_sha256=sha(dest/'stdout.txt'),historical_bitwise=all(matches),checkpoint_matches=matches)
            rows.append(r);write(dest/'result.json',r);write(out/'results.json',rows)
            print('SCRATCH_VALID',seed,mode,r['final_return'],r['train_transitions_per_s'],matches,flush=True)
    pairs=[]
    for seed in [1,4]:
        group={r['mode']:r for r in rows if r['seed']==seed}
        speeds={m:group[m]['train_transitions_per_s'] for m in modes}
        pairs.append(dict(seed=seed,steps_per_s=speeds,returns={m:group[m]['final_return'] for m in modes},avx2_speedup=speeds['exact']/speeds['reference'],combined_speedup=speeds['scratch']/speeds['reference'],incremental_speedup=speeds['scratch']/speeds['exact'],bitwise=all(r['historical_bitwise'] for r in group.values())))
    combined=statistics.median(p['combined_speedup'] for p in pairs);incremental=statistics.median(p['incremental_speedup'] for p in pairs);exact=all(p['bitwise'] for p in pairs)
    summary=dict(pairs=pairs,median_combined_speedup=combined,median_incremental_speedup=incremental,bitwise_parity=exact,screen_pass=exact and combined>=1.2 and incremental>1.0,release_claim=False)
    write(out/'summary.json',summary);print('SCRATCH_SUMMARY',json.dumps(summary),flush=True)
    return int(not exact)

if __name__=='__main__':
    raise SystemExit(main())
