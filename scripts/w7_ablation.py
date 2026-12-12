"""Exploratory W7 phase ablation on selected seeds. Not confirmatory."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from w7_paired import parse, sha, write, git


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',required=True,type=Path)
    p.add_argument('--original',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    binary=args.binary.resolve();original=args.original.resolve();out=args.out.resolve()
    root=Path.cwd();xml=root/'rust/assets/half_cheetah.xml'
    assert not git('status','--porcelain')
    out.mkdir(parents=True,exist_ok=False)
    library=Path(os.environ['MUJOCO_DYNAMIC_LINK_DIR'])/'libmujoco.so.3.17.0'
    hashes={str(x):sha(x) for x in [binary,xml,library,root/'Cargo.lock',Path(__file__).resolve()]}
    write(out/'manifest.json',dict(commit=git('rev-parse','HEAD'),hashes=hashes,selected_seeds=[1,4],exploratory=True,order={1:['off','full','update','rollout'],4:['rollout','update','full','off']}))
    rows=[]
    for seed,modes in [(1,['off','full','update','rollout']),(4,['rollout','update','full','off'])]:
        for mode in modes:
            assert all(sha(Path(x))==h for x,h in hashes.items())
            dest=out/f'seed-{seed}-{mode}';dest.mkdir()
            env=dict(os.environ,FERROFLOW_W7_GEMM_PHASE=mode,MATMUL_NUM_THREADS='1')
            cmd=[str(binary),str(seed),str(xml),str(dest/'checkpoints')]
            print('ABLATION_START',seed,mode,flush=True)
            t=time.monotonic()
            with (dest/'stdout.txt').open('w') as log:
                with subprocess.Popen(cmd,cwd=dest,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        if line.startswith(('W7_DIAG_MODE','W7_POINT','W7_DONE')):
                            print(seed,mode,line.rstrip(),flush=True)
                    code=proc.wait()
            assert code==0,(seed,mode,code)
            lines=(dest/'stdout.txt').read_text().splitlines()
            assert [s for s in lines if s.startswith('W7_DIAG_MODE,')]==[f'W7_DIAG_MODE,{mode}']
            result=parse(dest,seed,'gemm')
            result.update(seed=seed,mode=mode,wall_s=time.monotonic()-t,command=cmd,log_sha256=sha(dest/'stdout.txt'))
            if mode in ('off','full'):
                old_mode='default' if mode=='off' else 'gemm'
                old=json.loads((original/f'seed-{seed}-{old_mode}'/'result.json').read_text())
                result['historical_checkpoint_match']=[a['checkpoint_sha256']==b['checkpoint_sha256'] for a,b in zip(old['points'],result['points'])]
                result['historical_final_return_difference']=result['final_return']-old['final_return']
            rows.append(result);write(dest/'result.json',result);write(out/'results.json',rows)
            print('ABLATION_VALID',seed,mode,result['final_return'],result['train_transitions_per_s'],result['optimizer_updates'],result.get('historical_checkpoint_match'),flush=True)
    summary=[]
    for seed in [1,4]:
        group={r['mode']:r for r in rows if r['seed']==seed}
        assert len({r['points'][0]['checkpoint_sha256'] for r in group.values()})==1
        ref=group['off']
        for mode in ['off','update','rollout','full']:
            r=group[mode]
            summary.append(dict(seed=seed,mode=mode,final_return=r['final_return'],return_difference=r['final_return']-ref['final_return'],speedup=r['train_transitions_per_s']/ref['train_transitions_per_s'],steps_per_s=r['train_transitions_per_s'],auc=r['normalized_auc'],updates=r['optimizer_updates'],target=r['first_target'],historical_checkpoint_match=r.get('historical_checkpoint_match')))
    write(out/'summary.json',summary)
    print('ABLATION_SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
