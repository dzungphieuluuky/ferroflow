#!/usr/bin/env python3
"""Short process-paired rollout diagnostic, not a release benchmark."""
import hashlib,json,math,random,statistics as st,subprocess,sys
from pathlib import Path
PHASES=('sample_and_maybe_value','remaining_critic','old_cfm','update','boundary_sync')
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def ci(values):
 rng=random.Random(3701);n=len(values);samples=sorted(st.median([values[rng.randrange(n)] for _ in range(n)]) for _ in range(20000));return [samples[499],samples[19499]]
def parse(path,mode):
 lines=(path/'stdout.txt').read_text().splitlines();cfg=[s.split(',')[1:] for s in lines if s.startswith('PE36_CONFIG,')];assert cfg==[[mode,'64','false','42','16384','64','256','2','8','10','64']],cfg
 points=[];batched=mode.endswith('-batched')
 for line in lines:
  if not line.startswith('PE36_POINT,'):continue
  f=line.split(',')[1:];assert len(f)==16
  step,updates,delta,du=map(int,f[:4]);wall,avg=map(float,f[4:6]);p={name:dict(calls=int(f[6+2*i]),seconds=float(f[7+2*i])) for i,name in enumerate(PHASES)}
  assert delta==4096 and du==32 and p[PHASES[0]]['calls']==64 and p[PHASES[2]]['calls']==(8 if batched else 64) and p['update']['calls']==32 and p['boundary_sync']['calls']>=1
  assert p[PHASES[1]]['calls']==((2 if step==16384 else 1) if batched else (129 if step==16384 else 65)),p
  assert math.isfinite(wall) and wall>0 and math.isfinite(avg) and all(math.isfinite(x['seconds']) and x['seconds']>=0 for x in p.values())
  points.append(dict(steps=step,updates=updates,wall_s=wall,average_return=avg,phases=p))
 assert [x['steps'] for x in points]==[4096,8192,12288,16384];assert [x['updates'] for x in points]==[32,64,96,128]
 done=[s.split(',') for s in lines if s.startswith('PE36_DONE,')];assert len(done)==1 and done[0][1:3]==['16384','128'];assert all(math.isfinite(float(x)) for x in done[0][3:])
 steady=points[1:];seconds=sum(p['wall_s'] for p in steady)
 return dict(mode=mode,transitions_per_s=12288/seconds,seconds=seconds,phase_seconds={k:sum(p['phases'][k]['seconds'] for p in steady) for k in PHASES},phase_calls={k:sum(p['phases'][k]['calls'] for p in steady) for k in PHASES},points=points)
def main():
 binary=Path(sys.argv[1]).resolve(strict=True);root=Path(sys.argv[2]).resolve();root.mkdir(parents=True,exist_ok=False)
 write(root/'manifest.json',dict(binary=str(binary),sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),pairs=5,seed=42,lanes=64,warmup_rollouts=1,measured_rollouts=3,release_claim=False,target=1.15))
 summary={}
 for device in ['wgpu','flex']:
  pairs=[]
  for i in range(5):
   modes=[device,device+'-batched'];order=modes if i%2==0 else modes[::-1];results={}
   for mode in order:
    path=root/f'{device}-pair-{i+1}-{mode}';path.mkdir();cmd=[str(binary),mode,'64','unfenced'];write(path/'command.json',cmd);print('START',i+1,mode,flush=True)
    with (path/'stdout.txt').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    r=parse(path,mode);write(path/'result.json',r);results[mode]=r;print('RESULT',json.dumps({k:v for k,v in r.items() if k!='points'}),flush=True)
   a,b=[results[m] for m in modes];pairs.append(dict(pair=i+1,reference=a['transitions_per_s'],candidate=b['transitions_per_s'],ratio=b['transitions_per_s']/a['transitions_per_s'],reference_phase_seconds=a['phase_seconds'],candidate_phase_seconds=b['phase_seconds'],reference_calls=a['phase_calls'],candidate_calls=b['phase_calls']))
   write(root/f'{device}-partial.json',pairs)
  ratios=[p['ratio'] for p in pairs];median=st.median(ratios);interval=ci(ratios);summary[device]=dict(pairs=pairs,median_speedup=median,ci95=interval,reference_cv=st.stdev(p['reference'] for p in pairs)/st.mean(p['reference'] for p in pairs),candidate_cv=st.stdev(p['candidate'] for p in pairs)/st.mean(p['candidate'] for p in pairs),screen_pass=median>=1.15 and interval[0]>1,formal_gate=False)
  write(root/'partial-summary.json',summary)
 write(root/'summary.json',dict(devices=summary,release_claim=False,learning_gate=False));print('SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
