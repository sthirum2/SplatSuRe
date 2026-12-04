"""Exploratory downstream A/C progression from verified Stage 2 parents."""
from argparse import Namespace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from PIL import Image

OUT=Path(__file__).resolve().parent
PREVIOUS=OUT.parent/'museum_padding_full_validation_20261201'
sys.path.insert(0,str(PREVIOUS))
import chain as c
c.OUT=OUT
from run import HISTORY, historical_model

SIZE={2:(490,273),3:(980,546),4:(1960,1092)}
NATIVE={3:(980,546),4:(1959,1091)}

def generate(stage,arm,out):
    parent=c.OUT/f'{arm}_stage{stage-1}/model/train/ours_30000/renders'
    expected={Path(x).stem for x in c.read(c.AUTH)['train_names']}
    directory=out/'parent'
    directory.mkdir()
    for p in parent.glob('*.png'):
        with Image.open(p) as im:assert im.size==SIZE[stage-1]
        (directory/p.name).symlink_to(p)
    assert {p.stem for p in directory.iterdir()}==expected
    cmd=c.read(HISTORY/f'stage{stage}_B/stablesr.command.json')
    argv=cmd['argv'];dest=out/'generated'
    for name,path in [('init-img',directory),('outdir',dest)]:
        argv[argv.index('--'+name)+1]=str(path)
    c.write(out/'generation.command.json',cmd)
    t=time.monotonic()
    with (out/'generation.log').open('xb') as log:
        subprocess.run(argv,cwd=cmd['cwd'],env=os.environ|cmd['environment']|{'PYTHONDONTWRITEBYTECODE':'1'},
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    pairs={}
    for p in dest.iterdir():
        with Image.open(p) as im:
            im.load()
            assert im.size==SIZE[stage] and im.mode=='RGB'
        pairs[p.stem]={'corrected_sha256':c.sha(p),'parent_sha256':c.sha(directory/p.name)}
    assert set(pairs)==expected
    c.write(out/'target_manifest.json',{'elapsed_seconds':time.monotonic()-t,'targets':pairs})
    archive=Path(c.read(historical_model(stage).parent/'protocol.json')['arguments']['images'])
    c.assemble(out/'targets',archive,dest,pairs)

def proxy(stage,out):
    opts=['-s',c.SRC,'-m',out/'proxy','--images',out/'targets','-r',1,'--eval','--iterations',c.N]
    c.call(out,'proxy_training','src/train_lr.py',*opts,'--img_ext','jpg','--skip_test','--disable_viewer')
    c.call(out,'proxy_maps','src/weight_maps.py',*opts,'--ratio_threshold',1.7)
    records={}
    for n in c.read(c.AUTH)['train_names']:
        p=out/'proxy/weight_maps'/f'SR_{n}.pty'
        tensor=torch.load(p,map_location='cpu',weights_only=True)
        assert tensor.shape==SIZE[stage][::-1] and torch.isfinite(tensor).all()
        records[n]={'path':str(p),'sha256':c.sha(p)}
    c.write(out/'proxy_maps.json',records)

def train(stage,arm,out):
    torch.set_num_threads(2)
    original_model=historical_model(stage)
    prot=c.read(original_model.parent/'protocol.json')
    args=Namespace(**prot['arguments'])
    assert args.iterations==c.N and args.start_checkpoint is None
    args.images=str(out/'targets')
    args.lr_dir=str(c.OUT/f'{arm}_stage{stage-1}/model/train/ours_30000/renders')
    args.model_path=str(out/'model')
    spec=prot['input_manifest']
    _,orig,desc=c.maps.load_spec(spec['path'],spec['sha256'])
    provenance={}
    for step in range(2,stage+1):
        prefix='A' if step==2 and arm=='B' else arm
        rows=c.read(c.OUT/f'{prefix}_stage{step}/proxy_maps.json')
        orig[step]={n:c.maps.read_original(desc[step][n]|r) for n,r in rows.items()}
        provenance[step]=rows
    saved={stage:{n:{'sr':c.maps.native_average(orig,stage,n),
      'lr':torch.ones(desc[stage][n]['loss_grids']['lr'])} for n in desc[stage]}}
    hashes=c.train.snapshot(c.train.input_roots(args))
    c.write(out/'protocol.json',{'arguments':vars(args),'inputs':hashes,'map_lineage':provenance})
    source=(original_model.parent/'trainer.snapshot.py').read_text()
    assert hashlib.sha256(source.encode()).hexdigest()==prot['transformed_sha256']
    assert source.count('ACTIVE_GUARD')==1
    c.maps.write_exclusive(out/'trainer.snapshot.py',source.encode())
    seq=[json.loads(l)['camera'] for l in c.SEQ.read_text().splitlines()]
    def attach(cameras,upscale):
        c.maps.attach(cameras,saved,desc,stage,args.lr_dir,upscale,hashes)
    def verify(i,model,loss,camera,scene):
        assert camera.image_name==seq[i-1] and torch.isfinite(loss).item()
        gradients=[p.grad for optimizer in (model.optimizer,model.exposure_optimizer)
                   for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all().item() for g in gradients)
        if i==1:
            keys=('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity','_exposure')
            state={k:hashlib.sha256(getattr(model,k).detach().cpu().numpy().tobytes()).hexdigest() for k in keys}
            if arm!='A': assert state==c.read(c.OUT/f'A_stage{stage}/initialization.json')
            c.write(out/'initialization.json',state)
        if i%1000==0: print('Verified',i,model._xyz.shape[0],flush=True)
    _,lp,op,pp=c.train.parser_for(c.train.production_source())
    setattr(sys.modules['__main__'],'ACTIVE_GUARD',verify)
    ns={'__name__':'controlled','__file__':str(c.ROOT/'src/train.py'),'_dual_attach':attach,'_dual_loss':c.dual_loss}
    exec(compile(source,ns['__file__'],'exec'),ns)
    c.train.run_loop(ns,args,lp,op,pp)
    assert c.train.snapshot(c.train.input_roots(args))==hashes
    c.write(out/'checkpoint.json',c.check_checkpoint(out/'model'))

def main():
    assert c.read(c.OUT/'preflight.json')['validated']
    if len(sys.argv)>1:
        stage,arm=int(sys.argv[1]),sys.argv[2]
        folder=c.OUT/f'{arm}_stage{stage}'
        if len(sys.argv)==3:
            return train(stage,arm,folder)
        action=sys.argv[3]
        if action=='generate':
            folder.mkdir()
            return generate(stage,arm,folder)
        if action=='proxy':return proxy(stage,folder)
        if action=='render':
            return c.call(folder,'render','src/render.py','--model_path',folder/'model',
                          '--iteration',c.N,'--images','images','-r',{3:2,4:1}[stage],
                          '--img_ext','jpg','--upscale',1,'--eval')
        raise ValueError(action)
    for stage in (3,4):
        for arm in 'AC':
            out=c.OUT/f'{arm}_stage{stage}';out.mkdir()
            generate(stage,arm,out)
            proxy(stage,out)
            c.call(out,'training',__file__,stage,arm)
            c.call(out,'render','src/render.py','--model_path',out/'model','--iteration',c.N,
                   '--images','images','-r',{3:2,4:1}[stage],'--img_ext','jpg','--upscale',1,'--eval')
if __name__=='__main__':main()
