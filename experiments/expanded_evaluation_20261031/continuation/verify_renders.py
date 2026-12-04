"""Targeted image-only preflight. Unused historical checkpoints are out of scope."""
from pathlib import Path
import hashlib,json
from PIL import Image
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
V=ROOT/'experiments/dual_weight_v1/validation';OLD=ROOT/'experiments/progressive_weightmap_avg/Museum_matched_pair_20261023_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
expected={};anchors=[]
for p,root,key in [(V/'reconciled_20261028T031705Z/final_artifact_manifest.json',ROOT,None),(V/'progressive_20261028_v1/final_artifact_manifest_at_stop.json',ROOT,'files'),(V/'recovery_stage4_C_20261028_v1/artifact_manifest.json',ROOT,'files'),(OLD/'verification/overnight_stage34_20261024_v2/consolidated/artifact_manifest.json',OLD,'files')]:
 data=json.loads(p.read_text());anchors.append({'path':str(p),'sha256':sha(p)})
 for r in (data[key] if key else data):
  q=str(root/r['path']);h=r.get('sha256',r.get('observed_sha256'))
  if q in expected and expected[q]!=h:raise RuntimeError('Conflicting recorded hashes '+q)
  expected[q]=h
# Independent prior interpretation verified Stage2-4 images against these manifests.
context=json.loads((V/'museum_interpretation_20261028T170750Z_complete/analysis_context.json').read_text())
for a in anchors[:3]:assert a['sha256']==context['manifest_anchors'][a['path']]
bundles=[];failures=[]
for stage in range(1,5):
 for arm in ('S' if stage==1 else 'ABC'):
  p=OLD/'verification/overnight_stage34_20261024_v2/consolidated/evaluation/shared' if stage==1 else (V/f'reconciled_20261028T031705Z/evaluation_{arm}' if stage==2 else V/('recovery_stage4_C_20261028_v1/evaluation' if stage==4 and arm=='C' else f'progressive_20261028_v1/stage{stage}_{arm}/evaluation'))
  row={'scene':'Museum','stage':stage,'arm':arm,'path':str(p),'images':[],'status':'PASS'}
  try:
   names=sorted(x.name for x in (p/'renders').glob('*.png'))
   assert len(names)==38 and set(names)=={x.name for x in (p/'gt').glob('*.png')}
   for name in names:
    rec={'view':name,'GT_provenance_caveat':name=='00097.png'};sizes=[]
    for kind in ['renders','gt']:
     q=p/kind/name;h=sha(q);assert h==expected[str(q)],f'Hash mismatch {q}'
     with Image.open(q) as im:im.verify()
     with Image.open(q) as im:im.load();assert im.mode=='RGB';sizes.append(im.size)
     rec[kind]={'path':str(q),'sha256':h,'size_wh':list(sizes[-1])}
    assert sizes[0]==sizes[1],name
    row['images'].append(rec)
   assert len({tuple(x['gt']['size_wh']) for x in row['images']})==1
   print('VERIFIED',stage,arm,len(names),sizes[0],flush=True)
  except Exception as e:
   row['status']='FAIL';row['error']=str(e);failures.append({'stage':stage,'arm':arm,'error':str(e)})
  bundles.append(row)
for s in range(2,5):
 arms=[r for r in bundles if r['stage']==s and r['status']=='PASS']
 if len(arms)==3:
  for ix in range(38):
   assert len({r['images'][ix]['view'] for r in arms})==1
   assert len({r['images'][ix]['gt']['sha256'] for r in arms})==1
out={'scope':'held-out renders and matching frozen references only','historical_checkpoints_required':False,'anchors':anchors,'bundles':bundles,'isolated_failures':failures,'primary_views':38,'GT00097':'frozen inherited reference with unresolved provenance; retain primary38 and separate sensitivity37','ready_scenes_by_stage':{str(s):int(all(r['status']=='PASS' for r in bundles if r['stage']==s)) for s in range(1,5)}}
if failures:
 raise SystemExit('Museum render verification failed. Restore the missing or altered archive files: '+json.dumps(failures))
with (OUT/'render_readiness.json').open('x') as stream:
 json.dump(out,stream,indent=2)
 stream.write('\n')
