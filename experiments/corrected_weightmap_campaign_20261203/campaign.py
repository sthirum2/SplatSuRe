"""Adaptive Museum A/B/D/E validation with verified shared dependencies."""
from argparse import Namespace
from pathlib import Path
import hashlib,json,os,shutil,sys,zipfile
import numpy as np
from PIL import Image
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
V=OUT.parent/'museum_padding_full_validation_20261201'
B=OUT.parent/'museum_padding_end_to_end_20261202'
sys.path.insert(0,str(B))
import downstream as d
c=d.c
c.OUT=OUT
from run import BASELINES, canonical, historical_model
from experiments.dual_weight_v1.losses import nearest_reference

def current_run(s):
    return c.S2 if s==2 else historical_model(s).parent

def branch(s,arm):
    return 'DE' if s==2 and arm in ('D','E') else arm

def original_folder(s,arm):
    if s==2:return V/'C_stage2'
    if s==3 and arm=='E':return OUT/'D_stage3'
    return OUT/f'{arm}_stage{s}'

def checked_checkpoint(folder):
    rec=c.read(folder/'checkpoint.json')
    actual=c.check_checkpoint(folder/'model')
    assert actual==rec
    return rec

def preflight(*, check_only=False):
    refs=canonical(4)
    auth=c.read(c.AUTH)
    names=set(auth['train_names'])
    assert len(names)==263 and len(refs)==37 and '00097.png' not in refs
    assert all(c.sha(r['gt']['path'])==r['gt']['sha256'] for r in refs.values())
    assert not c.read(V/'promotion.json')['promote']
    for rec in auth['checkpoints']:
        if rec['name'] in ('stablesr_turbo','vqgan','openclip'):assert c.sha(rec['path'])==rec['sha256']
    for folder in (V/'C_stage1',V/'C_stage2',B/'C_stage3',B/'C_stage4'):checked_checkpoint(folder)
    stage2=c.read(V/'C_stage2/protocol.json')
    for name,r in c.read(V/'C_stage2/target_manifest.json').items():
        assert c.sha(r['parent_path'])==r['parent_sha256']
        assert c.sha(V/'C_stage2/targets'/(name+'.jpg'))==r['corrected_sha256']
    assert {Path(n).stem for n in names}==set(c.read(V/'C_stage2/target_manifest.json'))
    for stage in (2,3,4):
        folder=(V if stage==2 else B)/f'C_stage{stage}'
        p=c.read(folder/'protocol.json')
        a=p['arguments']
        assert a['arm']=='B' and a['start_checkpoint'] is None and a['iterations']==30000
        assert a['skip_test'] and a['gamma']==.4 and a['lambda_dssim']==.2
        hashes=c.train.snapshot(c.train.input_roots(Namespace(**a)))
        assert hashes==p['inputs']
        own=c.read(folder/'proxy_maps.json')
        assert set(own)==names
        assert all(c.sha(r['path'])==r['sha256'] for r in own.values())
        if stage>2:assert p['map_lineage'][str(stage)]==own
    if check_only:
        print('Verified the Museum archive, frozen targets, original maps, and reused checkpoints.')
        return
    c.write(OUT/'preflight.json',{'verified':True,'train_names':sorted(names),
        'heldout':{n:r['gt'] for n,r in refs.items()},
        'stage1':str(V/'C_stage1'),'B':{str(s):str((V if s==2 else B)/f'C_stage{s}') for s in (2,3,4)},
        'camera_sequence':str(c.SEQ),'camera_sequence_sha256':c.sha(c.SEQ),
        'corrected_map_variant':'Museum padding-study C is this campaign B',
        'stage2_common_inputs':stage2['arguments']})

def combine(orig,s,n,arm,sr_hw,lr_hw):
    w=orig[s][n]
    clipped=None
    if arm=='A': sr=w
    elif arm in ('B','C'):sr=c.maps.native_average(orig,s,n)
    else:
        prev=torch.stack([nearest_reference(orig[k][n],tuple(w.shape)).double() for k in range(1,s)])
        raw=(prev.mean(0) if arm in ('D','DE') else prev.sum(0))+w.double()
        clipped=nearest_reference((raw>1).to(w.dtype),tuple(sr_hw))
        sr=raw.clamp(0,1).to(w.dtype)
    lr=nearest_reference(1-c.maps.native_average(orig,s-1,n),tuple(lr_hw)) if arm=='C' else torch.ones(lr_hw)
    return nearest_reference(sr,tuple(sr_hw)),lr,clipped

def stage_parent(s,arm):
    if s==3:return OUT/f'{branch(2,arm)}_stage2'
    return OUT/f'{arm}_stage{s-1}'

def generate(s,arm,folder):
    if s==3 and arm=='E':
        ref=OUT/'D_stage3'
        assert c.read(ref/'checkpoint.json')['crc_ok']
        for fname in ('targets','generated','target_manifest.json','proxy_maps.json'):
            (folder/fname).symlink_to(ref/fname,target_is_directory=(ref/fname).is_dir())
        return
    # Historical generation helper expects an arm-named parent. Link the
    # shared DE Stage 2 fit under D only within this campaign.
    if s==3 and arm=='D':
        alias=OUT/'D_stage2'
        if not alias.exists():alias.symlink_to(OUT/'DE_stage2',target_is_directory=True)
    d.generate(s,arm,folder)

def fit(s,arm,folder):
    torch.set_num_threads(2)
    archived=current_run(s)
    p=c.read(archived/'protocol.json')
    args=Namespace(**p['arguments'])
    args.model_path=str(folder/'model')
    args.arm='C' if arm=='C' else 'A' if arm=='A' else 'B'
    if arm=='C':
        args.checkpoint_iterations = [7000, 14000, 21000, 28000, 30000]
    assert args.iterations==30000 and args.start_checkpoint is None and args.densify_until_iter==15000
    if s==2:
        opt=c.read(V/'C_stage2/protocol.json')['arguments']
        args.images=opt['images'];args.lr_dir=opt['lr_dir']
    else:
        args.images=str((folder/'targets').resolve(strict=True))
        args.lr_dir=str(stage_parent(s,arm)/'model/train/ours_30000/renders')
    spec=p['input_manifest']
    _,orig,desc=c.maps.load_spec(spec['path'],spec['sha256'])
    lineage={}
    for i in range(2,s+1):
        ref=original_folder(i,arm)
        rows=c.read(ref/'proxy_maps.json')
        orig[i]={n:c.maps.read_original(desc[i][n]|rec) for n,rec in rows.items()}
        lineage[i]=rows
    saved={s:{}}
    saturation={}
    sample=folder/'map_samples';sample.mkdir()
    for n,row in desc[s].items():
        grids=row['loss_grids']
        sr,lr,clipped=combine(orig,s,n,arm,grids['sr'],grids['lr'])
        saved[s][n]={'sr':sr,'lr':lr}
        saturation[n]={'one':int((sr==1).sum()),'zero':int((sr==0).sum()),
                       'pixels':sr.numel(),'mean':float(sr.mean()),'lr_mean':float(lr.mean()),
                       'strict_clipped':int(clipped.sum()) if clipped is not None else 0}
        if Path(n).stem in {'00064','00162','00272','00240','00042','00034','00104','00072'}:
            Image.fromarray(np.rint(sr.numpy()*255).astype('uint8')).save(sample/(Path(n).stem+'_SR.png'))
    c.write(folder/'weight_stats.json',saturation)
    del orig
    inputs=c.train.snapshot(c.train.input_roots(args))
    source=(archived/'trainer.snapshot.py').read_text()
    assert hashlib.sha256(source.encode()).hexdigest()==p['transformed_sha256']
    c.maps.write_exclusive(folder/'trainer.snapshot.py',source.encode())
    c.write(folder/'protocol.json',{'arguments':vars(args),'formulation':arm,'input_sha256':inputs,'map_lineage':lineage,
        'trainer_sha256':p['transformed_sha256'],'camera_sequence_sha256':c.sha(c.SEQ)})
    seq=[json.loads(x)['camera'] for x in c.SEQ.read_text().splitlines()]
    def attach(cameras,upscale):
        c.maps.attach(cameras,saved,desc,s,args.lr_dir,upscale,inputs)
    def guard(i,g,loss,cam,*unused):
        assert cam.image_name==seq[i-1] and torch.isfinite(loss).item()
        grads=[p.grad for o in (g.optimizer,g.exposure_optimizer) for group in o.param_groups for p in group['params'] if p.grad is not None]
        assert grads and all(torch.isfinite(x).all().item() for x in grads)
        if i==1:
            keys=('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity','_exposure')
            actual={k:hashlib.sha256(getattr(g,k).detach().cpu().numpy().tobytes()).hexdigest() for k in keys}
            old=(V if s==2 else B)/f'C_stage{s}'/'initialization.json'
            assert actual==c.read(old)
            c.write(folder/'initialization.json',actual)
        if i%1000==0:print('Verified',i,len(g._xyz),flush=True)
    mod=sys.modules['__main__']
    mod.ACTIVE_GUARD=guard
    mod.step_check=guard
    _,lp,op,pp=c.train.parser_for(c.train.production_source())
    ns={'__name__':'controlled','__file__':str(ROOT/'src/train.py'),'_dual_attach':attach,'_dual_loss':c.dual_loss}
    exec(compile(source,ns['__file__'],'exec'),ns)
    c.train.run_loop(ns,args,lp,op,pp)
    assert c.train.snapshot(c.train.input_roots(args))==inputs
    c.write(folder/'checkpoint.json',c.check_checkpoint(folder/'model'))

def dry_run():
    parser, _, _, _ = c.train.parser_for(c.train.production_source())
    assert parser.get_default('iterations') == 30000
    assert parser.get_default('normalize_sr_weights') is False
    assert parser.get_default('ssim_window_size') == 11
    assert parser.get_default('ssim_window_sigma') == 1.5
    print('Authenticated trainer and loss sources. CPU parser and campaign imports are ready.')
    if not BASELINES.is_file():
        print(f'Full preflight requires the external Museum manifest: {BASELINES}')


def main():
    if sys.argv[1:] == ['dry-run']:
        return dry_run()
    if sys.argv[1:] in (['preflight'], ['preflight', '--check-only']):
        try:
            return preflight(check_only='--check-only' in sys.argv[1:])
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(
                f'Campaign preflight failed: {error}\n'
                'Restore the authenticated Museum archive inputs at their recorded paths. '
                'For render_readiness.json, restore the archived copy or run verify_renders.py '
                'after restoring its source manifests and held-out frames. '
                'See analysis/corrected_weightmap_campaign_20261203/reproduction_commands.md.'
            ) from error
    assert c.read(OUT/'preflight.json')['verified']
    s=int(sys.argv[1]);arm=sys.argv[2]
    folder=OUT/f'{arm}_stage{s}'
    if len(sys.argv)==4 and sys.argv[3]=='train':return fit(s,arm,folder)
    folder.mkdir(exist_ok=True)
    if s>2 and not (folder/'target_manifest.json').is_file():generate(s,arm,folder)
    if s>2 and not (folder/'proxy_maps.json').is_file():d.proxy(s,folder)
    if not (folder/'checkpoint.json').is_file():
        c.launch([sys.executable,'-B',__file__,str(s),arm,'train'],folder,'training')
    if not (folder/'render.timing.json').is_file():
        c.call(folder,'render','src/render.py','--model_path',folder/'model','--iteration',30000,
               '--images','images','-r',{2:4,3:2,4:1}[s],'--img_ext','jpg','--upscale',1,'--eval')

if __name__=='__main__':main()
