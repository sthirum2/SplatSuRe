"""Score matched Stage 4 wavelet-target arms at permitted LR or native evaluation grid."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,sobel

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
EXP=ROOT/'experiments/museum_stage_schedule_20261201'
ARCHIVE=EXP.parent/'museum_tone_anchor_20261201'
sys.path.insert(0,str(EXP))
import run

def load(path,size=None):
    with Image.open(path) as im:
        assert im.mode=='RGB'
        return np.asarray(im.resize(size,Image.Resampling.BICUBIC) if size else im,dtype=np.float32)/255

def tone_metrics(x,y):
    d=x-y
    weight=np.array([.2126,.7152,.0722])
    lum=d@weight
    tone=gaussian_filter(d,(2,2,0))
    return {'rgb_mae':float(np.abs(d).mean()),'tone_rgb_mae':float(np.abs(tone).mean()),
            'tone_luma_mae':float(np.abs(tone@weight).mean()),
            'mid_luma_mae':float(np.abs(gaussian_filter(lum,1.5)-gaussian_filter(lum,4.5)).mean()),
            'fine_luma_mae':float(np.abs(lum-gaussian_filter(lum,1.5)).mean()),
            'sobel_mae':float(sum(np.abs(sobel(lum,axis=i)[1:-1,1:-1]).mean() for i in (0,1))/16)}

def score_bundle(root, label, paths, gt, grid):
    bundle=root/label
    (bundle/'renders').mkdir(parents=True)
    (bundle/'gt').mkdir()
    inventory={}
    for name,path in paths.items():
        if grid is not None:
            with Image.open(path) as im:
                im.resize(grid,Image.Resampling.BICUBIC).save(bundle/'renders'/name)
            with Image.open(gt[name]) as im:
                im.save(bundle/'gt'/name)
        else:
            (bundle/'renders'/name).symlink_to(path)
            (bundle/'gt'/name).symlink_to(gt[name])
        inventory[name]={'render_sha256':run.sha(bundle/'renders'/name),'gt_sha256':run.sha(bundle/'gt'/name)}
    run.write(bundle/'evaluation_sha256.json',inventory)
    run.launch([sys.executable,'-B','src/metrics.py','-m',str(bundle)],bundle,'metrics')
    assert 'LPIPS calculation error' not in (bundle/'metrics.log').read_text()
    per=next(iter(run.read(bundle/'per_view.json').values()))
    assert all(per[m].keys()==gt.keys() for m in run.METRICS)
    return {n:{**{m:per[m][n] for m in run.METRICS},
               **tone_metrics(load(bundle/'renders'/n),load(bundle/'gt'/n))}
            for n in gt}

def visual(root, preds, gt, names):
    for name in names:
        d=root/'comparisons'/Path(name).stem
        d.mkdir(parents=True)
        imgs={'GT':gt[name],**{a:p[name] for a,p in preds.items()}}
        loaded={}
        for label,path in imgs.items():
            with Image.open(path) as im:
                im.save(d/(label+'.png'))
                loaded[label]=np.asarray(im,dtype=np.int16)
        errors={a:np.abs(loaded[a]-loaded['GT']) for a in preds}
        for a,err in errors.items():
            Image.fromarray(err.astype(np.uint8)).save(d/f'abs_{a}_minus_GT.png')
        conv=(errors['wavelet']-errors['control']).mean(2)
        rgba=np.stack((np.maximum(conv,0),np.maximum(-conv,0),np.zeros_like(conv)),axis=2)
        Image.fromarray(np.rint(np.clip(rgba/63.75,0,1)*255).astype(np.uint8)).save(d/'red_control_green_wavelet.png')
        Image.fromarray(np.abs(loaded['wavelet']-loaded['control']).astype(np.uint8)).save(d/'abs_wavelet_minus_control.png')

def main():
    split=sys.argv[1]
    assert split in ('train','heldout')
    full='--full' in sys.argv
    root=OUT/('full_'+split if full else split)
    root.mkdir()
    if split=='train':
        chosen={'all_training':run.read(run.HISTORY/'authenticated_inputs.json')['train_names']}
        original=run.baseline_protocol(4)['arguments']
        photo=Path(original['source_path'])/'images_16'
        gt={Path(n).with_suffix('.png').name:photo/n for n in chosen['all_training']}
        audit=run.read(ARCHIVE.parents[1]/'analysis/museum_tone_anchor_20261201/parent_audit.json')['per_view']
        assert all(run.sha(p)==audit[p.name]['photo_sha256'] for p in gt.values())
        grid=(122,68)
        groups={key:{Path(n).with_suffix('.png').name for n in chosen[key]} for key in chosen}
    else:
        gt={n:run.verified(r['gt']) for n,r in run.canonical(4).items()}
        grid=None
        groups={'heldout':set(gt)}
    prefix='full_' if full else 'pilot_'
    dirs={'control':EXP/f'full_control/renders_{split}_wavelet_campaign' if full
           else ARCHIVE/f'archived_control_renders_{split}',
           'wavelet':EXP/f'{prefix}wavelet/renders_{split}_wavelet_campaign'}
    paths={k:{n:d/n for n in gt} for k,d in dirs.items()}
    for d in dirs.values():
        assert {p.name for p in d.iterdir()}==gt.keys()
    if split=='heldout':
        assert (EXP/'promotion.json').is_file(), 'Record the training-only decision before native evaluation'
    data={label:score_bundle(root,label,p,gt,grid) for label,p in paths.items()}
    if split=='train':
        parent_rows={Path(r['view']).stem+'.png':r for r in run.read(run.HISTORY/'stage4_B/rgb_source_inventory.json')}
        parent={}
        for name,target in gt.items():
            path=run.verified(parent_rows[name])
            parent[name]=tone_metrics(load(path,grid),load(target))
        run.write(root/'stage3_parent_measured_lr.json', {
            'means':{m:float(np.mean([r[m] for r in parent.values()])) for m in next(iter(parent.values()))},
            'per_camera':parent})
    means={}
    for group,names in groups.items():
        means[group]={'views':len(names),'metrics':{}}
        for m in data['control'][next(iter(names))]:
            a=np.array([data['control'][n][m] for n in sorted(names)])
            b=np.array([data['wavelet'][n][m] for n in sorted(names)])
            sign=1 if m in ('PSNR','SSIM') else -1
            change=sign*(b-a)
            means[group]['metrics'][m]={'control':float(a.mean()),'wavelet':float(b.mean()),
                                       'improved':int((change>0).sum()),'regressed':int((change<0).sum()),
                                       'tied':int((change==0).sum())}
    run.write(root/'scores.json',{'means':means,'per_camera':data})
    if split=='heldout':
        visual(root,paths,gt,[n for n in ('00073.png','00105.png','00161.png','00241.png','00273.png') if n in gt])
    if split=='heldout':
        crops(root, paths, gt, {'00105.png':(831,35,1103,307), '00161.png':(1059,388,1331,660),
                              '00273.png':(456,116,728,388)})
    else:
        crops(root, paths, {}, {'00064.png':(825,100,1215,425), '00042.png':(700,280,1005,550),
                               '00162.png':(800,415,1200,690)})
    print(means,flush=True)

def crops(root, paths, gt, boxes):
    for name,box in boxes.items():
        scene=root/'full_resolution'/Path(name).stem
        scene.mkdir(parents=True)
        sources={a:images[name] for a,images in paths.items()}
        if name in gt:
            sources={'GT':gt[name],**sources}
        width,height=box[2]-box[0],box[3]-box[1]
        panel=Image.new('RGB',(width*len(sources),height+24),'white')
        draw=ImageDraw.Draw(panel)
        for i,(label,path) in enumerate(sources.items()):
            with Image.open(path) as image:
                image.save(scene/(label+'.png'))
                crop=image.crop(box)
                crop.save(scene/(label+'_crop.png'))
                panel.paste(crop,(width*i,24))
                draw.text((width*i+3,3),label,fill='black')
        panel.save(scene/'labeled_crops.png')

if __name__=='__main__':
    main()
