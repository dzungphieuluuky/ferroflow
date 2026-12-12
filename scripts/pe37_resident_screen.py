#!/usr/bin/env python3
"""Incremental paired screen for immutable device-resident FPO++ inputs."""
import hashlib,json,math,random,statistics as st,subprocess,sys
from pathlib import Path
PHASES=('sample_and_value','remaining_critic','old_cfm','update','boundary_sync','prepare_and_release')
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def ci(xs):
 rng=random.Random(3702);n=len(xs);s=sorted(st.median([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(20000));return [s[499],s[19499]]
def parse(path,mode):
 lines=(path/'stdout.txt').read_text().splitlines();cfg=[l.split(',')[1:] for l in lines if l.startswith('PE36_CONFIG,')];assert cfg==[[mode,'64','false','42','16384','64','256','2','8','10','64']],cfg
 resident=mode.endswith('-resident');points=[]
 for line in lines:
  if not line.startswith('PE36_POINT,'):continue
  f=line.split(',')[1:];assert len(f)==18,f
  step,updates,delta,du=map(int,f[:4]);wall,avg=map(float,f[4:6]);phases={name:dict(calls=int(f[6+2*i]),seconds=float(f[7+2*i])) for i,name in enumerate(PHASES)}
  assert delta==4096 and du==32 and phases['sample_and_value']['calls']==64 and phases['old_cfm']['calls']==8 and phases['update']['calls']==32
  assert phases['remaining_critic']['calls']==(2 if step==16384 else 1) and phases['boundary_sync']['calls']>=1 and phases['prepare_and_release']['calls']==(2 if resident else 1),phases
  assert wall>0 and math.isfinite(wall) and math.isfinite(avg) and all(math.isfinite(x['seconds']) and x['seconds']>=0 for x in phases.values())
  points.append(dict(steps=step,updates=updates,wall_s=wall,average_return=avg,phases=phases))
 assert [x['steps'] for x in points]==[4096,8192,12288,16384];assert [x['updates'] for x in points]==[32,64,96,128]
 done=[x.split(',') for x in lines if x.startswith('PE36_DONE,')];assert len(done)==1 and done[0][1:3]==['16384','128'] and all(math.isfinite(float(x)) for x in done[0][3:])
 steady=points[1:];seconds=sum(x['wall_s'] for x in steady)
 return dict(mode=mode,transitions_per_s=12288/seconds,seconds=seconds,phase_seconds={k:sum(x['phases'][k]['seconds'] for x in steady) for k in PHASES},points=points)
def main():
 binary=Path(sys.argv[1]).resolve(strict=True);root=Path(sys.argv[2]).resolve();root.mkdir(parents=True,exist_ok=False)
 write(root/'manifest.json',dict(binary=str(binary),sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),seed=42,pairs=5,target=1.10,release_claim=False,logical_cache_bytes=1900544))
 summary={}
 for device in ['wgpu','flex']:
  modes=[device+'-batched',device+'-resident'];pairs=[]
  for i in range(5):
   results={}
   for mode in (modes if i%2==0 else modes[::-1]):
    p=root/f'{device}-pair-{i+1}-{mode}';p.mkdir();cmd=[str(binary),mode,'64','unfenced'];write(p/'command.json',cmd);print('START',i+1,mode,flush=True)
    with (p/'stdout.txt').open('w') as out:subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True)
    r=parse(p,mode);write(p/'result.json',r);results[mode]=r;print('RESULT',json.dumps({k:v for k,v in r.items() if k!='points'}),flush=True)
   a,b=[results[m] for m in modes];pairs.append(dict(pair=i+1,reference=a['transitions_per_s'],candidate=b['transitions_per_s'],ratio=b['transitions_per_s']/a['transitions_per_s'],reference_phase_seconds=a['phase_seconds'],candidate_phase_seconds=b['phase_seconds']))
   write(root/f'{device}-partial.json',pairs)
  ratios=[p['ratio'] for p in pairs];median=st.median(ratios);interval=ci(ratios);summary[device]=dict(pairs=pairs,median_speedup=median,ci95=interval,reference_cv=st.stdev(p['reference'] for p in pairs)/st.mean(p['reference'] for p in pairs),candidate_cv=st.stdev(p['candidate'] for p in pairs)/st.mean(p['candidate'] for p in pairs),screen_pass=median>=1.10 and interval[0]>1,formal_gate=False)
  write(root/'partial-summary.json',summary)
 write(root/'summary.json',dict(devices=summary,release_claim=False,learning_gate=False));print('SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
