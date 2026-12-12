#!/usr/bin/env python3
"""Contemporary paired GPU learning screen with unchanged PE-36 evaluator."""
import hashlib,json,statistics as st,subprocess,sys
from pathlib import Path
from pe36_learning import parse,ci,write,MARGIN,TARGET

def orders(candidate):
 if candidate=='wgpu-batched':
  a=('wgpu','wgpu-batched');return [a if i%2==0 else a[::-1] for i in range(5)]
 assert candidate=='wgpu-resident'
 a,b,c='wgpu','wgpu-batched','wgpu-resident'
 return [(a,b,c),(c,b,a),(b,a,c),(c,a,b),(a,c,b)]

def compare(results,reference,candidate):
 pairs=[]
 for seed in range(1,6):
  a=next(r for r in results if r['seed']==seed and r['mode']==reference);b=next(r for r in results if r['seed']==seed and r['mode']==candidate)
  pairs.append(dict(seed=seed,reference_final=a['final_return'],candidate_final=b['final_return'],return_diff=b['final_return']-a['final_return'],auc_diff=b['auc']-a['auc'],speedup=b['transitions_per_s']/a['transitions_per_s'],reference_gain=a['gain'],candidate_gain=b['gain'],reference_target=a['target'],candidate_target=b['target'],identical_snapshots=sum(x['actor_sha256']==y['actor_sha256'] for x,y in zip(a['points'],b['points'])),identical_episode_sets=sum(x['episode_returns']==y['episode_returns'] for x,y in zip(a['points'],b['points']))))
 diffs=[p['return_diff'] for p in pairs];speeds=[p['speedup'] for p in pairs];aucs=[p['auc_diff'] for p in pairs];lower,upper=ci(diffs,st.mean)
 ref_gain=st.median(p['reference_gain'] for p in pairs);cand_gain=st.median(p['candidate_gain'] for p in pairs)
 verdict='PASS_SCREEN' if lower>=-MARGIN and ref_gain>0 and cand_gain>0 else ('FAIL_SCREEN' if upper < -MARGIN else 'INCONCLUSIVE')
 return dict(reference=reference,candidate=candidate,pairs=pairs,mean_return_diff=st.mean(diffs),return_diff_ci95=[lower,upper],margin=MARGIN,mean_auc_diff=st.mean(aucs),auc_diff_ci95=ci(aucs,st.mean),median_speedup=st.median(speeds),speedup_ci95=ci(speeds,st.median),reference_median_gain=ref_gain,candidate_median_gain=cand_gain,learning_verdict=verdict,formal_performance_gate=False)

def main():
 binary=Path(sys.argv[1]).resolve(strict=True);root=Path(sys.argv[2]).resolve();candidate=sys.argv[3];smoke='--smoke' in sys.argv[4:];root.mkdir(parents=True,exist_ok=False)
 sequence=orders(candidate);sequence=sequence[:1] if smoke else sequence
 write(root/'manifest.json',dict(binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),candidate=candidate,smoke=smoke,seed_order=sequence,margin=MARGIN,target=TARGET,bootstrap_repetitions=20000,release_claim=False))
 results=[]
 for seed,order in enumerate(sequence,1):
  paired=[]
  for mode in order:
   path=root/f'seed-{seed}-{mode}';path.mkdir();cmd=[str(binary),mode,str(seed),str(path)]+(['--smoke'] if smoke else [])
   write(path/'command.json',cmd);print('LEARNING_START',seed,mode,flush=True)
   with (path/'stdout.txt').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
   result=parse(path,mode,seed,smoke);write(path/'result.json',result);results.append(result);paired.append(result)
   with (root/'results.jsonl').open('a') as f:f.write(json.dumps(result,allow_nan=False)+'\n')
   print('LEARNING_RESULT',json.dumps({k:v for k,v in result.items() if k!='points'}),flush=True)
  assert len({r['points'][0]['actor_sha256'] for r in paired})==1
  assert all(r['points'][0]['episode_returns']==paired[0]['points'][0]['episode_returns'] for r in paired)
 summary=dict(smoke=smoke,candidate=candidate,valid_runs=len(results),initial_actor_and_episode_parity=True,transitions=sum(r['transitions'] for r in results),updates=sum(r['updates'] for r in results),eval_episodes=sum(len(p['episode_returns']) for r in results for p in r['points']),snapshots=sum(len(r['points']) for r in results),comparisons={},release_claim=False)
 if not smoke:
  comparisons=[('wgpu','wgpu-batched')]
  if candidate=='wgpu-resident':comparisons.extend([('wgpu','wgpu-resident'),('wgpu-batched','wgpu-resident')])
  for a,b in comparisons:summary['comparisons'][f'{a}_vs_{b}']=compare(results,a,b)
 write(root/'summary.json',summary);print('LEARNING_SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
