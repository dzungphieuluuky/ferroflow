#!/usr/bin/env python3
"""Preregistered matched FPO++ learning screen; never a release speedup claim."""
import hashlib
import json
import math
import random
import statistics as st
import struct
import subprocess
import sys
from pathlib import Path

# Fixed return scale from the analytic Pendulum cost upper bound, not observed returns.
MARGIN = 0.05 * 200 * 0.1 * (math.pi**2 + 0.1*8**2 + 0.001*2**2)
TARGET = -40.0
ORDERS = [('native','flex','wgpu'),('wgpu','flex','native'),('flex','native','wgpu'),('wgpu','native','flex'),('native','wgpu','flex')]

def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def checkpoint(p):
    raw=p.read_bytes()
    assert raw[:4]==b'FFP1'
    assert struct.unpack_from('<QQQ',raw,4)==(3,1,4)
    off=28
    for expected in [(12,64),(64,64),(64,64),(64,1)]:
        i,o=struct.unpack_from('<QQ',raw,off);off+=16
        assert (i,o)==expected
        count=i*o+o
        vals=struct.unpack_from('<'+'f'*count,raw,off);off+=4*count
        assert all(math.isfinite(x) for x in vals)
    assert off==len(raw)
    return hashlib.sha256(raw).hexdigest()

def parse(path,mode,seed,smoke):
    total,episodes,interval=(8192,2,4096) if smoke else (204800,30,20480)
    expected_points=list(range(0,total+1,interval))
    lines=(path/'stdout.txt').read_text().splitlines()
    configs=[x.split(',')[1:] for x in lines if x.startswith('PE36_LEARN_CONFIG,')]
    assert configs==[[mode,str(seed),str(total),str(episodes),str(interval),'64','64','256','2','8','2','10','64','Aspo']],configs
    ep={};points=[];done=[]
    for line in lines:
        f=line.split(',')
        if f[0]=='PE36_LEARN_EP':
            _,step,reset,noise,length,ret,term,trunc=f
            step,reset,noise,length=map(int,[step,reset,noise,length]);ret=float(ret)
            assert step in expected_points and length==200 and term=='false' and trunc=='true'
            assert math.isfinite(ret) and -326<=ret<=0
            ep.setdefault(step,[]).append((reset,noise,ret))
        elif f[0]=='PE36_LEARN_POINT':
            _,step,updates,train_s,eval_s,checkpoint_s,mean=f
            step,updates=int(step),int(updates)
            train_s,eval_s,checkpoint_s,mean=map(float,[train_s,eval_s,checkpoint_s,mean])
            assert updates==step//4096*32
            assert all(math.isfinite(v) for v in [train_s,eval_s,checkpoint_s,mean]) and train_s>=0 and eval_s>0 and checkpoint_s>0
            values=ep[step]
            assert [(a,b) for a,b,_ in values]==[(100001+i,200001+i) for i in range(episodes)]
            returns=[r for _,_,r in values]
            assert abs(st.mean(returns)-mean)<1e-7
            points.append(dict(steps=step,updates=updates,train_s=train_s,eval_s=eval_s,checkpoint_s=checkpoint_s,mean_return=mean,episode_returns=returns,actor_sha256=checkpoint(path/f'actor-{step}.bin')))
        elif f[0]=='PE36_LEARN_DONE': done.append(f)
    assert [p['steps'] for p in points]==expected_points and set(ep)==set(expected_points)
    assert len(done)==1 and list(map(int,done[0][1:4]))==[total,total//4096*32,len(points)]
    train_s,rolling=map(float,done[0][4:]);assert math.isfinite(train_s) and train_s>0 and math.isfinite(rolling)
    assert points[0]['train_s']==0 and all(b['train_s']>a['train_s'] for a,b in zip(points,points[1:]))
    auc=sum((b['steps']-a['steps'])*(a['mean_return']+b['mean_return'])/2 for a,b in zip(points,points[1:]))/total
    target=next((dict(steps=p['steps'],train_s=p['train_s']) for p in points if p['mean_return']>=TARGET),None)
    return dict(mode=mode,seed=seed,transitions=total,updates=total//4096*32,initial_return=points[0]['mean_return'],final_return=points[-1]['mean_return'],gain=points[-1]['mean_return']-points[0]['mean_return'],auc=auc,training_seconds=train_s,transitions_per_s=total/train_s,target=target,target_censored=target is None,points=points)

def ci(values,stat):
    rng=random.Random(3601);n=len(values)
    samples=sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(20000))
    return [samples[499],samples[19499]]

def main():
    binary=Path(sys.argv[1]).resolve(strict=True);root=Path(sys.argv[2]).resolve()
    smoke='--smoke' in sys.argv[3:];root.mkdir(parents=True,exist_ok=False)
    orders=ORDERS[:1] if smoke else ORDERS
    write(root/'manifest.json',dict(binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),smoke=smoke,seed_order=orders,margin=MARGIN,target=TARGET,bootstrap_repetitions=20000,release_claim=False))
    results=[]
    for seed,order in enumerate(orders,1):
        seed_results=[]
        for mode in order:
            path=root/f'seed-{seed}-{mode}';path.mkdir()
            command=[str(binary),mode,str(seed),str(path)]+(['--smoke'] if smoke else [])
            write(path/'command.json',command)
            print('LEARNING_START',seed,mode,flush=True)
            with (path/'stdout.txt').open('w') as out:
                subprocess.run(command,stdout=out,stderr=subprocess.STDOUT,check=True)
            result=parse(path,mode,seed,smoke)
            write(path/'result.json',result);results.append(result);seed_results.append(result)
            with (root/'results.jsonl').open('a') as f: f.write(json.dumps(result,allow_nan=False)+'\n')
            print('LEARNING_RESULT',json.dumps({k:v for k,v in result.items() if k!='points'}),flush=True)
        assert len({r['points'][0]['actor_sha256'] for r in seed_results})==1,'initial actor mismatch'
        assert all(r['points'][0]['episode_returns']==seed_results[0]['points'][0]['episode_returns'] for r in seed_results),'initial evaluation mismatch'
    summary=dict(smoke=smoke,valid_runs=len(results),initial_actor_and_episode_parity=True,transitions=sum(r['transitions'] for r in results),eval_episodes=sum(len(p['episode_returns']) for r in results for p in r['points']),release_claim=False,comparisons={})
    if not smoke:
        for mode in ['flex','wgpu']:
            pairs=[]
            for seed in range(1,6):
                a=next(r for r in results if r['seed']==seed and r['mode']=='native');b=next(r for r in results if r['seed']==seed and r['mode']==mode)
                pairs.append(dict(seed=seed,native_final=a['final_return'],candidate_final=b['final_return'],return_diff=b['final_return']-a['final_return'],auc_diff=b['auc']-a['auc'],speedup=b['transitions_per_s']/a['transitions_per_s'],native_gain=a['gain'],candidate_gain=b['gain'],native_target=a['target'],candidate_target=b['target']))
            diffs=[p['return_diff'] for p in pairs];aucs=[p['auc_diff'] for p in pairs];speeds=[p['speedup'] for p in pairs]
            lower,upper=ci(diffs,st.mean)
            native_gain=st.median(p['native_gain'] for p in pairs);candidate_gain=st.median(p['candidate_gain'] for p in pairs)
            verdict='PASS_SCREEN' if lower>=-MARGIN and native_gain>0 and candidate_gain>0 else ('FAIL_SCREEN' if upper < -MARGIN else 'INCONCLUSIVE')
            summary['comparisons'][mode]=dict(pairs=pairs,mean_return_diff=st.mean(diffs),return_diff_ci95=[lower,upper],margin=MARGIN,mean_auc_diff=st.mean(aucs),auc_diff_ci95=ci(aucs,st.mean),median_speedup=st.median(speeds),speedup_ci95=ci(speeds,st.median),native_median_gain=native_gain,candidate_median_gain=candidate_gain,learning_verdict=verdict,formal_performance_gate=False)
    write(root/'summary.json',summary)
    print('LEARNING_SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__': main()
