"""Versioned adaptive Museum early-stage validation."""
from argparse import Namespace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from PIL import Image
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(OUT.parent/'museum_stage_schedule_20261201'))
from run import launch, maps, read, sha, train, write
from experiments.dual_weight_v1.losses import dual_loss
H=ROOT/'experiments/progressive_weightmap_avg/Museum_matched_pair_20261023_v1'
VALID=ROOT/'experiments/museum_padding_validation_20261201'
S2=ROOT/'experiments/dual_weight_v1/runs/Museum_stage2_B_reconciled_20261028T031705Z'
SEQ=S2.parents[1]/'validation/reconciled_20261028T031705Z/camera_sequence_B.jsonl'
AUTH=ROOT/'experiments/dual_weight_v1/validation/progressive_20261028_v1/authenticated_inputs.json'
SRC=ROOT/'data/tandt/Museum_v2'
STOCK1=H/'inputs/shared/stage1_stablesr'
STOCK2=H/'inputs/shared/stage2_stablesr'
A1=H/'shared/stage1/Museum'
AC_PARENT=A1/'train/ours_30000/renders'
PY=sys.executable
N=30000

def call(out,label,tool,*args):
    launch([PY,'-B',tool,*map(str,args)],out,label)

def check_checkpoint(model):
    f=model/'chkpnt30000.pth'
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
    s,i=torch.load(f,map_location='cpu',weights_only=False)
    assert i==N and torch.isfinite(s[1]).all()
    return {'path':str(f),'sha256':sha(f),'iteration':i,'gaussians':int(s[1].shape[0]),'crc_ok':True}

def assemble(dest,old,generated,manifest):
    dest.mkdir()
    for p in sorted(old.glob('*.jpg')):
        candidate=generated/(p.stem+'.png')
        if p.stem in manifest:
            assert sha(candidate)==manifest[p.stem]['corrected_sha256']
            os.link(candidate,dest/p.name)
        else:
            shutil.copyfile(p,dest/p.name)
    assert len(list(dest.iterdir()))==301

def stage1():
    a=check_checkpoint(A1)
    ih=read(ROOT/'analysis/museum_stage_schedule_20261201/historical_integrity.json')
    assert a['sha256']==ih['1']['checkpoints']['30000']['sha256']
    ref=read(H/'verification/matched_stage2_v1/stablesr_source_inventory.json')
    by={Path(r['path']).stem:r['sha256'] for r in ref}
    names={Path(n).stem for n in read(AUTH)['train_names']}
    for p in AC_PARENT.glob('*.png'):
        assert sha(p)==by[p.stem]
    assert names=={p.stem for p in AC_PARENT.glob('*.png')}
    write(OUT/'stage1_AB_control.json',a)
    out=OUT/'C_stage1'
    out.mkdir()
    pair=read(OUT/'stage1_all/manifest.json')['pairs']
    assert set(pair)==names
    assemble(out/'targets',STOCK1,OUT/'stage1_all/corrected',pair)
    cmd=read(H/'executed_shared_stage1_command.json')['argv']
    cmd[cmd.index('-m')+1]=str(out/'model')
    cmd[cmd.index('--images')+1]=str(out/'targets')
    launch(cmd+['--disable_viewer'],out,'training')
    write(out/'checkpoint.json',check_checkpoint(out/'model'))
    render(out,1)

def render(out,stage):
    call(out,'render','src/render.py','--model_path',out/'model','--iteration',N,
         '--images','images','-r',{1:8,2:4}[stage],'--img_ext','jpg','--upscale',1,'--eval','--skip_test')

def stage2_targets():
    out=OUT/'C_stage2'
    out.mkdir()
    parent=OUT/'C_stage1/model/train/ours_30000/renders'
    names={Path(n).stem for n in read(AUTH)['train_names']}
    assert {p.stem for p in parent.glob('*.png')}==names
    input_dir=out/'inputs';input_dir.mkdir()
    for p in sorted(parent.glob('*.png')):
        with Image.open(p) as im: assert im.size==(245,136)
        (input_dir/p.name).symlink_to(p)
    command=read(VALID/'stage2_all/command.json')
    src=Path(command['argv'][2])
    assert sha(src)==command['paired_source_sha256']
    snapshot=out/'paired_runner.py'
    shutil.copyfile(src,snapshot)
    argv=command['argv'];argv[2]=str(snapshot)
    argv[argv.index('--init-img')+1]=str(input_dir)
    argv[argv.index('--outdir')+1]=str(out/'stock_witness_branch')
    fix=out/'generated';fix.mkdir()
    env=command['environment'];env['MUSEUM_ALIGNED_TARGETS']=str(fix)
    write(out/'generation.command.json',command)
    with (out/'generation.log').open('xb') as log:
        subprocess.run(argv,cwd=command['cwd'],env=os.environ|env,stdout=log,stderr=subprocess.STDOUT,check=True)
    pair={}
    for p in sorted(fix.glob('*.png')):
        with Image.open(p) as im: assert im.size==(493,289) and im.mode=='RGB'
        pair[p.stem]={'corrected_sha256':sha(p),'parent_path':str(parent/p.name),'parent_sha256':sha(parent/p.name)}
    assert set(pair)==names
    write(out/'target_manifest.json',pair)
    assemble(out/'targets',STOCK2,fix,pair)

def proxy(arm):
    out=OUT/f'{arm}_stage2'
    model=out/'proxy'
    image=STOCK2 if arm=='A' else out/'targets'
    base=['-s',SRC,'-m',model,'--images',image,'-r',1,'--eval','--iterations',N]
    call(out,'proxy_training','src/train_lr.py',*base,'--img_ext','jpg','--skip_test','--disable_viewer')
    call(out,'proxy_maps','src/weight_maps.py',*base,'--ratio_threshold',1.7)
    records={}
    for name in read(AUTH)['train_names']:
        p=model/'weight_maps'/f'SR_{name}.pty'
        t=torch.load(p,map_location='cpu',weights_only=True)
        assert t.shape==(289,493) and torch.isfinite(t).all()
        records[name]={'path':str(p),'sha256':sha(p)}
    write(out/'proxy_maps.json',records)

def train_s2(arm):
    torch.set_num_threads(2)
    out=OUT/f'{arm}_stage2'
    prot=read(S2/'protocol.json')
    args=Namespace(**prot['arguments'])
    args.model_path=str(out/'model')
    assert args.iterations==N and args.start_checkpoint is None and args.densify_until_iter==15000
    if arm=='B':
        args.images=str(VALID/'stage2_corrected_targets')
        pairs=read(VALID/'stage2_all/manifest.json')['pairs']
        for name,r in pairs.items():
            assert sha(Path(args.images)/(name+'.jpg'))==r['corrected_sha256']
            assert sha(Path(args.lr_dir)/(name+'.png'))==r['parent_sha256']
    if arm=='C':
        args.images=str(out/'targets')
        args.lr_dir=str(OUT/'C_stage1/model/train/ours_30000/renders')
    source=train.production_source()
    _,lp,op,pp=train.parser_for(source)
    original=(S2/'trainer.snapshot.py').read_text()
    assert hashlib.sha256(original.encode()).hexdigest()==prot['transformed_sha256']
    _,orig,desc=maps.load_spec(prot['input_manifest']['path'],prot['input_manifest']['sha256'])
    use=read(OUT/('C_stage2' if arm=='C' else 'A_stage2')/'proxy_maps.json')
    orig[2]={n:maps.read_original(desc[2][n]|r) for n,r in use.items()}
    saved={2:{n:{'sr':maps.native_average(orig,2,n),'lr':torch.ones(desc[2][n]['loss_grids']['lr'])} for n in use}}
    hashes=train.snapshot(train.input_roots(args))
    write(out/'protocol.json',{'arguments':vars(args),'inputs':hashes,'maps':use,'source_sha256':prot['transformed_sha256']})
    maps.write_exclusive(out/'trainer.snapshot.py',original.encode())
    seq=[json.loads(l)['camera'] for l in SEQ.read_text().splitlines()]
    def attach(cameras,upscale):
        maps.attach(cameras,saved,desc,2,args.lr_dir,upscale,hashes)
    def step_check(i,model,loss,camera):
        assert camera.image_name==seq[i-1]
        if i==1:
            keys=('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity','_exposure')
            state={k:hashlib.sha256(getattr(model,k).detach().cpu().numpy().tobytes()).hexdigest() for k in keys}
            if arm!='A': assert state==read(OUT/'A_stage2/initialization.json')
            write(out/'initialization.json',state)
        if i%1000==0:
            print('Verified',i,model._xyz.shape[0],flush=True)
    setattr(sys.modules['__main__'],'step_check',step_check)
    ns={'__name__':'controlled','__file__':str(ROOT/'src/train.py'),'_dual_attach':attach,'_dual_loss':dual_loss}
    exec(compile(original,ns['__file__'],'exec'),ns)
    train.run_loop(ns,args,lp,op,pp)
    assert train.snapshot(train.input_roots(args))==hashes
    write(out/'checkpoint.json',check_checkpoint(out/'model'))

def main():
    if len(sys.argv)>1:
        op=sys.argv[1]
        if op=='stage1': return stage1()
        if op=='targets': return stage2_targets()
        if op=='proxy': return proxy(sys.argv[2])
        if op=='train': return train_s2(sys.argv[2])
        if op=='render': return render(OUT/f'{sys.argv[2]}_stage2',2)
        raise ValueError(op)
    stage1()
    stage2_targets()
    (OUT/'A_stage2').mkdir()
    (OUT/'B_stage2').mkdir()
    for arm in ('A','B','C'):
        out=OUT/f'{arm}_stage2'
        if arm!='B': proxy(arm)
        call(out,'training',__file__,'train',arm)
        render(out,2)
if __name__=='__main__':main()
