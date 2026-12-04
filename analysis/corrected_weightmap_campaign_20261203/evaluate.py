"""Score only complete Museum adaptive runs at matched stage-specific grids."""
import csv,importlib.util,json,sys
from pathlib import Path
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
EXP=ROOT/'experiments'/OUT.name
spec=importlib.util.spec_from_file_location('metrics_helpers',ROOT/'analysis/museum_stage_schedule_20261201/evaluate.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
V=ROOT/'analysis/museum_padding_full_validation_20261201'
B=ROOT/'analysis/museum_padding_end_to_end_20261202'
read=lambda p:json.loads(Path(p).read_text())

def reused(stage):
    if stage==1:return V/'stage1_heldout_245x136','C'
    if stage==2:return V/'stage2_heldout_490x273','C'
    return B/f'stage{stage}_heldout_{grid(stage)[0]}x{grid(stage)[1]}','C'

def grid(s):return {1:(245,136),2:(490,273),3:(980,546),4:(1959,1091)}[s]

def aggregate(rows):
    return {k:float(np.mean([r[k] for r in rows.values()])) for k in next(iter(rows.values()))}

def materialize(stage,arm):
    if stage==1 or arm=='B':
        archived,label=reused(stage)
        p=read(archived/'scores.json')['per_camera'][label]
        assert len(p)==37 and '00097.png' not in p
        return p,archived/label/'renders',archived/'reference'
    d=OUT/'results'/f'stage{stage}_{arm}_evaluation'
    if (d/'scores.json').is_file():
        return read(d/'scores.json')['per_camera'],d/'scored/renders',d/'scored/gt'
    d.mkdir()
    rec=read(EXP/f'{arm}_stage{stage}/checkpoint.json')
    assert rec['crc_ok'] and rec['iteration']==30000
    archived,label=reused(stage)
    witness=read(archived/label/'evaluation_sha256.json')
    source=EXP/f'{arm}_stage{stage}/model/test/ours_30000/renders'
    gt={n:archived/'reference'/n for n in witness}
    assert len(gt)==37 and '00097.png' not in gt
    assert all(m.run.sha(p)==witness[n]['gt_sha256'] for n,p in gt.items())
    predictions={n:source/n for n in gt}
    for p in predictions.values():
        with Image.open(p) as i:assert i.mode=='RGB' and i.size==grid(stage)
    rows=m.score_bundle(d,'scored',predictions,gt,None)
    for n,p in predictions.items():
        x,y=[m.load(q) for q in (p,gt[n])]
        err=np.abs(x-y)
        h=round(err.shape[0]*.06)
        rows[n]['bottom_rgb_mae']=float(err[-h:].mean())
        edge=np.ones(err.shape[:2],bool);w=round(err.shape[1]*.06)
        edge[h:-h,w:-w]=False
        rows[n]['border_rgb_mae']=float(err[edge].mean())
    m.run.write(d/'scores.json',{'views':len(rows),'per_camera':rows,'aggregate':aggregate(rows)})
    return rows,d/'scored/renders',d/'scored/gt'

def collect():
    records={}
    scores=[]
    for stage in range(1,5):
        arms=['shared'] if stage==1 else ['B']+[k for k in ('A','DE','C','D','E') if
               (OUT/'results'/f'stage{stage}_{k}_evaluation/scores.json').is_file()]
        stage_rows={}
        for arm in arms:
            rows,renders,gt=materialize(stage,arm)
            folder=(Path(read(EXP/'preflight.json')['stage1']) if stage==1 else
                    Path(read(EXP/'preflight.json')['B'][str(stage)]) if arm=='B' else EXP/f'{arm}_stage{stage}')
            checkpoint=read(folder/'checkpoint.json')
            rt={p.name.split('.')[0]:read(p)['wall_seconds'] for p in folder.glob('*.timing.json')}
            if (folder/'target_manifest.json').is_file():
                target_record=read(folder/'target_manifest.json')
                if 'elapsed_seconds' in target_record:rt['StableSR']=target_record['elapsed_seconds']
            weight=None
            if (folder/'weight_stats.json').is_file():
                stats=read(folder/'weight_stats.json')
                weight={k:sum(x[k] for x in stats.values())/sum(x['pixels'] for x in stats.values()) for k in ('one','zero','strict_clipped') if k in next(iter(stats.values()))}
                weight['mean']=float(np.mean([v['mean'] for v in stats.values()]))
            stage_rows[arm]={'aggregate':aggregate(rows),'camera_metrics':rows,'renders':str(renders),'gt':str(gt),
                             'reused':stage==1 or arm=='B','gaussians':checkpoint['gaussians'],
                             'checkpoint':checkpoint,'wall_seconds':rt,'weight_stats':weight,
                             'lineage_folder':str(folder)}
            scores.append({'stage':stage,'arm':arm,**aggregate(rows),'gaussians':checkpoint['gaussians']})
        if stage==2 and 'DE' in stage_rows:
            stage_rows['D']=stage_rows['E']=stage_rows['DE']
        if 'A' in stage_rows:
            base=stage_rows['A']['camera_metrics']
            for arm,entry in stage_rows.items():
                if arm=='A':continue
                counts={}
                for key in entry['aggregate']:
                    if key not in next(iter(base.values())):continue
                    gain=np.array([entry['camera_metrics'][n][key]-base[n][key] for n in sorted(base)])
                    if key not in ('SSIM','PSNR'):gain=-gain
                    bootstrap=np.random.default_rng(20261203).choice(gain,size=(10000,len(gain)),replace=True).mean(1)
                    counts[key]={'improved':int((gain>0).sum()),'regressed':int((gain<0).sum()),
                                 'ties':int((gain==0).sum()),'mean_gain':float(gain.mean()),
                                 'paired_camera_bootstrap_ci95':np.quantile(bootstrap,[.025,.975]).tolist()}
                entry['versus_A']=counts
        records[stage]=stage_rows
    payload=OUT/'results'/'campaign.json'
    pending=payload.with_suffix('.json.pending')
    pending.write_text(json.dumps(records,indent=2))
    pending.replace(payload)
    with (OUT/'results'/'aggregate.csv').open('w',newline='') as f:
        cols=list(dict.fromkeys(k for row in scores for k in row))
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(scores)
    with (OUT/'results'/'report_tables.md').open('w') as f:
        for s,rows in records.items():
            f.write(f'## Stage {s} · {grid(s)[0]} × {grid(s)[1]} · 37 views\n\n')
            keys=('SSIM','PSNR','LPIPS','fine_luma_mae','mid_luma_mae','tone_rgb_mae','sobel_mae','bottom_rgb_mae')
            f.write('| Arm | '+' | '.join(keys)+' | Gaussians |\n|---|'+'---:|'*(len(keys)+1)+'\n')
            for arm,r in rows.items():
                if arm=='DE':continue
                f.write('| '+arm+' | '+' | '.join(f'{r["aggregate"][k]:.6f}' for k in keys)+f' | {r["gaussians"]:,} |\n')
            f.write('\n')
    with (OUT/'results'/'paired_counts.md').open('w') as f:
        f.write('# Per-camera changes against corrected A\n\n')
        f.write('Each cell gives improvements / regressions / ties. Camera resampling intervals in campaign.json are descriptive for a single scene and training seed.\n\n')
        keys=('SSIM','PSNR','LPIPS','fine_luma_mae','mid_luma_mae','tone_rgb_mae','sobel_mae','bottom_rgb_mae','border_rgb_mae')
        f.write('| Stage | Arm | '+' | '.join(keys)+' |\n|---:|---|'+'---:|'*len(keys)+'\n')
        for s,rows in records.items():
            for arm,r in rows.items():
                if arm=='A' or (s==2 and arm in ('D','E')) or 'versus_A' not in r:continue
                cells=[' / '.join(str(r['versus_A'][k][q]) for q in ('improved','regressed','ties')) for k in keys]
                f.write(f'| {s} | '+('D/E' if arm=='DE' else arm)+' | '+' | '.join(cells)+' |\n')

if __name__=='__main__':
    if len(sys.argv)>1:materialize(int(sys.argv[1]),sys.argv[2])
    collect()
    # Keep review artifacts current while the sequential GPU worker runs.
    # A presentation failure is logged independently of valid metrics.
    if len(sys.argv)>1:
        import subprocess
        for name in ('manifest.py','present.py','detail.py','runtime_report.py','final_comparison.py'):
            with (OUT/'logs'/f'{name}.log').open('a') as log:
                proc=subprocess.run([sys.executable,'-B',str(OUT/name)],stdout=log,stderr=subprocess.STDOUT)
                if proc.returncode:
                    print(f'{name} failed. See {log.name}.',file=sys.stderr)
