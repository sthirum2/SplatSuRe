"""Build review boards and native comparisons from completed, authenticated scores."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.ndimage import sobel
from PIL import Image,ImageDraw,ImageFont

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
EXP=ROOT/'experiments'/OUT.name
FONT=Path('/usr/share/fonts/truetype/dejavu')
BG='#101b29';WHITE='#eef3f9';MUTED='#c1d0df';ACCENT='#76e3cf'
read=lambda p:json.loads(Path(p).read_text())

def l(d,x,y,t,sz=28,bold=False,color=WHITE):
    f=ImageFont.truetype(str(FONT/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),sz)
    d.text((x,y),t,font=f,fill=color)

def canvas(title,subtitle):
    im=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(im)
    d.rectangle((0,0,1919,7),fill=ACCENT)
    l(d,56,42,title,50,True);l(d,56,116,subtitle,27,color=MUTED)
    return im,d

def methods():
    im,d=canvas('Corrected StableSR, matched weight maps','Museum · 37 held-out views · 30,000 nominal iterations per reconstruction stage')
    rows=[('A','Current stage Wₛ','Unweighted LR'),('B','Mean(W₁ … Wₛ)','Unweighted LR'),
          ('C','Mean(W₁ … Wₛ)','1 − mean(W₁ … Wₛ₋₁) for LR L1 and SSIM'),
          ('D','Clip(mean(prior) + Wₛ, 0, 1)','Unweighted LR'),
          ('E','Clip(sum(W₁ … Wₛ), 0, 1)','Unweighted LR')]
    for i,(arm,sr,lr) in enumerate(rows):
        y=220+i*115
        d.rounded_rectangle((56,y,1864,y+92),radius=10,fill='#182b40')
        l(d,87,y+21,arm,37,True,ACCENT);l(d,185,y+24,sr,31,True);l(d,925,y+28,lr,28)
    l(d,56,828,'Stage 1 shared  ·  Stage 2 D/E shared  ·  Stage 3 D/E targets and original maps shared',28,True)
    l(d,56,881,'Crop before resizing at Stages 1–2 is an implementation fix. Stage 4 uses each arm’s own parent.',25,color=MUTED)
    l(d,56,932,'Nearest-floor maps  ·  γ = 0.4  ·  λDSSIM = 0.2  ·  adaptive Gaussian capacity',25,color=MUTED)
    im.save(OUT/'slides/01_methods.png')

def numbers(data):
    im,d=canvas('Museum results by stage','Corrected preprocessing throughout  |  37 matched held-out views, excluding 00097')
    stage_labels={1:'245 × 136',2:'490 × 273',3:'980 × 546',4:'1959 × 1091'}
    for i,(s,rows) in enumerate(data.items()):
        x=55+(i%2)*940;y=187+(i//2)*409
        l(d,x,y,f'Stage {s}  ·  {stage_labels[int(s)]}',31,True,ACCENT)
        for dx,t in zip((0,235,422,610),('Arm','SSIM ↑','PSNR ↑','LPIPS ↓')):l(d,x+dx,y+49,t,24,True)
        real=[(k,r) for k,r in rows.items() if k!='DE' and not (s=='2' and k in ('D','E'))]
        if s=='2' and 'DE' in rows:real.append(('D/E',rows['DE']))
        for j,(k,r) in enumerate(sorted(real)):
            yy=y+92+j*50
            d.rectangle((x-7,yy-4,x+820,yy+35),fill='#192c41' if j%2==0 else BG)
            ag=r['aggregate']
            for dx,t in zip((0,235,422,610),(k+(' · reused' if r['reused'] else ''),f'{ag["SSIM"]:.5f}',f'{ag["PSNR"]:.3f}',f'{ag["LPIPS"]:.5f}')):
                l(d,x+dx,yy,t,23)
        absent=[k for k in 'ABCDE' if k not in rows] if s!='1' else []
        if absent:l(d,x,y+358,'Unscored: '+', '.join(absent),22,color=MUTED)
    l(d,55,1020,'Different stage rasters. Interpret each row within its stage.',22,color=MUTED)
    im.save(OUT/'slides/02_quantitative.png')

def map_references(data):
    """Index effective maps for the same representative training camera."""
    folder=OUT/'visuals'/'map_samples'
    folder.mkdir(exist_ok=True)
    for s,rows in data.items():
        for arm,row in rows.items():
            if s=='2' and arm in ('D','E'):continue
            if row['reused']:continue
            source=Path(row['lineage_folder'])/'map_samples'/'00064_SR.png'
            if source.is_file():
                dest=folder/f'{arm}_stage{s}_00064_SR.png'
                if not dest.exists():dest.symlink_to(source)
    (folder/'README.md').write_text(
        '# Museum training camera 00064\n\n'
        'These PNGs display the same training-camera map for each completed fit on a fixed zero-to-one grayscale. '
        'A value of 255 means full SR weight. Stage 1 shows the original W1 map. '
        'The Stage 2 DE file is shared by both arms. '
        'The weight maps are training artifacts. Held-out evaluation cameras never contribute weight maps.\n')

def full_visuals(data):
    rows={k:data['4'][k] for k in 'ABCDE' if k in data['4']}
    assert 'A' in rows and len(rows)>1
    alt=min((k for k in rows if k!='A'),key=lambda k:rows[k]['aggregate']['sobel_mae'])
    base=rows['A']['camera_metrics'];candidate=rows[alt]['camera_metrics']
    gains={n:base[n]['sobel_mae']-candidate[n]['sobel_mae'] for n in base}
    rank=sorted(gains,key=gains.get)
    good=rank[-1];typical=rank[len(rank)//2]
    if gains[rank[0]]<0:bad=rank[0];bad_type='Sobel regression'
    else:
        bad=max((n for n in rank if n not in (good,typical)),key=lambda n:candidate[n]['bottom_rgb_mae']-base[n]['bottom_rgb_mae'])
        bad_type='Worst bottom-strip change'
    cases=[('detail_improvement',good,'Largest Sobel reduction' if gains[good]>0 else 'Smallest Sobel regression'),('typical',typical,'Median Sobel change'),('regression',bad,bad_type)]
    other='D' if alt=='E' else 'E'
    if other in rows:
        other_rows=rows[other]['camera_metrics']
        remaining=[n for n in rank if n not in (good,typical,bad)]
        witness=max(remaining,key=lambda n:other_rows[n]['sobel_mae']-base[n]['sobel_mae'])
        label='Sobel regression' if other_rows[witness]['sobel_mae']>base[witness]['sobel_mae'] else 'Weakest Sobel change'
        cases.append((other+'_regression',witness,f'{other} · {label}'))
    cases.append(('stained_glass','00273.png','Stained-glass crossbars'))
    output=[]
    for kind,n,label in cases:
        comparison=other if kind==other+'_regression' else alt
        candidate=rows[comparison]['camera_metrics']
        folder=OUT/'visuals'/f'{kind}_{Path(n).stem}';folder.mkdir(exist_ok=True)
        names={'GT':Path(rows['A']['gt'])/n,**{k:Path(v['renders'])/n for k,v in rows.items()}}
        imgs={k:np.asarray(Image.open(p).convert('RGB'),dtype=np.int16) for k,p in names.items()}
        assert all(a.shape==(1091,1959,3) for a in imgs.values())
        def h(p):return sha256(Path(p).read_bytes()).hexdigest()
        expected=read(EXP/'preflight.json')['heldout'][n]['sha256']
        assert h(names['GT'])==expected
        for k,p in names.items():
            link=folder/f'{k}.png'
            if not link.exists():link.symlink_to(p.resolve())
        errors={k:abs(v-imgs['GT']) for k,v in imgs.items() if k!='GT'}
        def edge_error(image):
            residual=(image-imgs['GT']) @ np.array([.2126,.7152,.0722])
            return sum(abs(sobel(residual,axis=axis)) for axis in (0,1))
        difference=edge_error(imgs['A'])-edge_error(imgs[comparison])
        if kind=='detail_improvement':
            # Rank fixed-sized, non-overlapping image tiles by absolute Sobel error
            # reduction. Report the selection rule with the illustrated case.
            options=[(float(difference[y:y+256,x:x+300].mean()),x,y)
                      for y in (40,296,552,808) for x in (40,340,640,940,1240,1540)]
            _,x,y=max(options)
        elif kind.endswith('regression'):
            if bad_type.startswith('Worst bottom'):
                x,y=800,835
            else:
                _,x,y=min((float(difference[y:y+256,x:x+300].mean()),x,y)
                          for y in (40,296,552,808) for x in (40,340,640,940,1240,1540))
        else:x,y=(830,300)
        box=(355,80,915,360) if kind=='stained_glass' else (x,y,x+300,y+256)
        data_crop={}
        for k,v in imgs.items():
            im=Image.fromarray(v.astype(np.uint8)).crop(box)
            im.save(folder/(k+'_crop.png'));data_crop[k]=im
        for k,err in errors.items():
            Image.fromarray(err.astype(np.uint8)).save(folder/(k+'_absolute_error.png'))
            if k!='A':
                gain=(errors['A']-err).mean(2)
                rgb=np.stack((np.maximum(-gain,0),np.maximum(gain,0),gain*0),axis=2)
                Image.fromarray(np.rint(np.clip(rgb*4,0,255)).astype(np.uint8)).save(folder/(k+'_redA_greenVariant.png'))
        cw,ch=box[2]-box[0],box[3]-box[1]
        step=cw+16
        im=Image.new('RGB',(max(1920,110+len(data_crop)*step),229+3*(ch+65)),BG)
        d=ImageDraw.Draw(im)
        d.rectangle((0,0,im.width-1,7),fill=ACCENT)
        l(d,55,32,f'{Path(n).stem}  |  {label}',43,True)
        l(d,55,97,f'Native 1:1 pixels  ·  identical crop {box}',25,color=MUTED)
        subtitle='Absolute error at 1× display gain  ·  signed error at 4×  ·  green favors each variant, red favors A'
        l(d,55,139,subtitle,24,color=MUTED)
        for i,(k,crop) in enumerate(data_crop.items()):
            xx=55+i*step
            l(d,xx,193,k,27,True);im.paste(crop,(xx,232))
            if k=='GT':
                continue
            for j,(suffix,label2) in enumerate((('absolute_error','Absolute error'),('redA_greenVariant','Error change vs A')),1):
                path=folder/f'{k}_{suffix}.png'
                if not path.is_file():
                    continue
                yy=232+j*(ch+65)
                l(d,xx,yy-35,label2,21)
                with Image.open(path) as panel:im.paste(panel.crop(box),(xx,yy))
        im.save(folder/'matched_board.png')
        output.append({'camera':n,'role':kind,'criterion':label,'comparison':comparison,'crop':box,'path':str(folder)})
    (OUT/'visuals'/'selection.json').write_text(json.dumps({'alternative':alt,'views':output},indent=2))
    return alt,output

def highlights(data):
    alt,views=full_visuals(data)
    d4=data['4'];a,b=d4['A']['aggregate'],d4[alt]['aggregate']
    im,d=canvas('What changed at final resolution','Native held-out crops  |  strongest completed alternative by mean Sobel error')
    folder=Path(views[0]['path'])
    for i,k in enumerate(('GT',*(arm for arm in 'ABCDE' if arm in d4))):
        x=55+i*302
        with Image.open(folder/(k+'_crop.png')) as crop:im.paste(crop,(x,242))
        l(d,x,192,k,31,True,ACCENT if k==alt else WHITE)
    l(d,55,546,f'{alt} vs A: LPIPS {b["LPIPS"]-a["LPIPS"]:+.5f}  ·  SSIM {b["SSIM"]-a["SSIM"]:+.5f}  ·  Sobel {b["sobel_mae"]-a["sobel_mae"]:+.5f}',30,True)
    l(d,55,621,'The full-size set includes an improved view, a median view, and a regression witness.',25,color=MUTED)
    l(d,55,684,'Corrected alignment is the baseline. Inspect thin structures against GT before claiming recovery.',25,color=MUTED)
    l(d,55,747,'Next: replicate only a meaningful structural gain at matched compute and track tone/borders.',25,color=MUTED)
    im.save(OUT/'slides/03_visual_findings.png')

if __name__=='__main__':
    methods()
    data=read(OUT/'results/campaign.json')
    numbers(data)
    map_references(data)
    if 'A' in data['4'] and len(data['4'])>1 and '--no-visual' not in sys.argv:highlights(data)
