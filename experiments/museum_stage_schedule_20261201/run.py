"""Run the matched Stage 4 wavelet-target diagnostic."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiments.dual_weight_v1 import maps, train
from experiments.dual_weight_v1.losses import nearest_reference

PACKAGE = ROOT / 'experiments/dual_weight_v1'
HISTORY = PACKAGE / 'validation/progressive_20261028_v1'
STAGE2 = PACKAGE / 'validation/reconciled_20261028T031705Z'
BASELINES = ROOT / 'experiments/expanded_evaluation_20261031/continuation/render_readiness.json'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='0', PYTHONPATH=str(ROOT),
           OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
METRICS = ('SSIM', 'PSNR', 'LPIPS')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    maps.write_exclusive(path, maps.json_bytes(data))


def sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verified(record):
    p = Path(record['path'])
    assert sha(p) == record['sha256'], p
    return p


def historical_model(stage):
    suffix = 'reconciled_20261028T031705Z' if stage == 2 else 'progressive_20261028_v1'
    return PACKAGE / 'runs' / f'Museum_stage{stage}_B_{suffix}' / 'model'


def baseline_protocol(stage):
    return read(historical_model(stage).parent / 'protocol.json')


def launch(argv, out, label):
    write(out / f'{label}.command.json', {'argv': argv, 'cwd': str(ROOT),
          'environment': {k: ENV[k] for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}})
    print(time.strftime('%H:%M:%S'), out.relative_to(ROOT), label, flush=True)
    started = time.monotonic()
    with (out / f'{label}.log').open('xb') as log:
        subprocess.run(argv, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
    write(out / f'{label}.timing.json', {'wall_seconds': time.monotonic() - started})


def baseline_bundles(stage):
    return {b['arm']: b for b in read(BASELINES)['bundles']
            if b['stage'] == stage and b['scene'] == 'Museum' and b['arm'] in ('S', 'A', 'B')}


def clean_views(bundle):
    return {r['view']: r for r in bundle['images']
            if r['view'] != '00097.png' and not r['GT_provenance_caveat']}


def canonical(stage):
    bundles = baseline_bundles(stage)
    rows = clean_views(bundles['S' if stage == 1 else 'B'])
    assert len(rows) == 37
    for bundle in bundles.values():
        other = clean_views(bundle)
        assert rows.keys() == other.keys()
        for name, row in other.items():
            assert row['gt']['sha256'] == rows[name]['gt']['sha256']
    return rows


PREVIOUS = ROOT / 'experiments/museum_native_supervision_20261129'
NATIVE = PREVIOUS / 'native_retry/stage4'
START = NATIVE / 'model/chkpnt7000.pth'

def tensor_hashes(model):
    keys = ('_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity', '_exposure')
    return {key: hashlib.sha256(getattr(model, key).detach().cpu().numpy().tobytes()).hexdigest()
            for key in keys}

def train_stage(arm, out):
    torch.set_num_threads(2)
    stage=4
    baseline=baseline_protocol(stage)
    inputs=read(OUT/'inputs.json')
    old=Path(inputs['archived_short_control']).parent
    design=read(old/'design.json')
    assert arm in ('control','wavelet')
    full='--full' in sys.argv
    original=train.production_source()
    parser, lp, op, pp=train.parser_for(original)
    args=parser.parse_args(read(HISTORY/'stage4_B/training_argv.json'))
    assert vars(args)|{'model_path':str(historical_model(stage))}==baseline['arguments']
    assert str(torch.__version__)==baseline['torch']
    args.model_path=str(out/'model')
    args.densify_until_iter=0
    final=30000 if full else 3001
    args.iterations=final
    args.save_iterations=[final]
    args.checkpoint_iterations=[final]
    args.test_iterations=[final]
    if arm=='wavelet':
        args.images=inputs['treatment_targets']
    hashes=train.snapshot(train.input_roots(args))
    expected=inputs['original_input_sha256']
    if arm=='wavelet':
        original_target=Path(baseline['arguments']['images'])
        expected={p:h for p,h in expected.items() if Path(p).parent!=original_target}
        expected.update(inputs['treatment_sha256'])
    assert hashes==expected
    assert all(inputs['original_input_sha256'][p]==h for p,h in baseline['input_hashes'].items())
    spec=baseline['input_manifest']
    _,originals,descriptions=maps.load_spec(spec['path'],spec['sha256'])
    camera_path=STAGE2/'camera_sequence_B.jsonl'
    sequence=[json.loads(line)['camera'] for line in camera_path.read_text().splitlines()]
    assert len(sequence)==30000 and set(sequence)==set(descriptions[stage]) and len(set(sequence))==263
    assert not {Path(n).stem for n in sequence}&{Path(n).stem for n in canonical(stage)}
    asset=Path(inputs['normalized_start'])
    assert sha(asset)==design['normalized_start_sha256']
    state=torch.load(asset,map_location='cuda',weights_only=False)
    weights=[torch.nn.Parameter(p) for p in state['gaussians']]
    fixed_count=design['fixed_count']
    assert fixed_count==587469 and all(p.shape[0]==fixed_count for p in weights)
    old_config=read(old/'control/configuration.json')
    config={**old_config,'arguments':vars(args),'target_sha256':hashes,'optimizer_steps':final-1}
    assert config['checkpoint_sha256']==sha(asset)
    assert config['camera_sequence_sha256']==sha(camera_path)
    fixed_keys={'model_path','images','iterations','save_iterations','checkpoint_iterations','test_iterations'}
    assert {k:v for k,v in vars(args).items() if k not in fixed_keys}=={
        k:v for k,v in old_config['arguments'].items() if k not in fixed_keys}
    write(out/'configuration.json',config)
    snapshot = NATIVE / 'trainer.snapshot.py'
    assert sha(snapshot) == read(NATIVE / 'completed.json')['artifact_sha256']['trainer.snapshot.py']
    source = snapshot.read_text()
    for anchor, replacement in [
        ('    _dual_attach(scene.getTrainCameras(), upscale)',
         '    _dual_attach(scene.getTrainCameras(), upscale)\n    _restore_fixed(gaussians, opt)'),
        ('        loss.backward()', '        loss = _objective(iteration, loss, image, gt_sr, viewpoint_cam)\n        loss.backward()'),
    ]:
        assert source.count(anchor) == 1
        source = source.replace(anchor, replacement)
    maps.write_exclusive(out / 'trainer.snapshot.py', source.encode())
    fixed_parameters = {}

    def attach(cameras, upscale):
        assert train.snapshot(train.input_roots(args)) == hashes
        stage_maps = {}
        for name, desc in descriptions[stage].items():
            grids = desc['loss_grids']
            sr = nearest_reference(maps.native_average(originals, stage, name), tuple(grids['sr']))
            stage_maps[name] = {'sr': sr, 'lr': torch.ones(grids['lr'], dtype=torch.float32)}
        maps.attach(cameras, {stage: stage_maps}, {stage: descriptions[stage]}, stage, args.lr_dir, upscale, hashes)
        originals.clear()

    def restore(model, opt):
        keys=('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity')
        model.active_sh_degree=state['active_sh_degree']
        model.spatial_lr_scale=state['spatial_lr_scale']
        for key,p in zip(keys,weights):
            setattr(model,key,p)
            fixed_parameters[key]=p
        model.max_radii2D=torch.zeros(fixed_count,device='cuda')
        model.training_setup(opt)
        write(out/'verified_initialization.json',tensor_hashes(model))

    def objective(iteration, loss, render, target, camera):
        return loss

    def verify(iteration, loss, camera, model):
        assert camera.image_name == sequence[iteration - 1]
        assert all(getattr(model, key) is value and value.shape[0] == fixed_count
                   for key, value in fixed_parameters.items())
        assert torch.isfinite(loss).item()
        if iteration % 1000 == 0 or iteration == final:
            print('Verified iteration', iteration, 'loss', float(loss.detach()), 'Gaussian count', fixed_count, flush=True)

    namespace = {'__name__': 'controlled_trainer', '__file__': str(ROOT / 'src/train.py'),
                 '_dual_attach': attach, '_verify_iteration': verify, '_restore_fixed': restore,
                 '_objective': objective}
    exec(compile(source, namespace['__file__'], 'exec'), namespace)
    train.run_loop(namespace, args, lp, op, pp)
    assert train.snapshot(train.input_roots(args)) == hashes


def main():
    if len(sys.argv) >= 4 and sys.argv[1]=='train':
        train_stage(sys.argv[2],Path(sys.argv[3]))
        return
    full=sys.argv[1:]==['--full']
    final=30000 if full else 3001
    arms=('control','wavelet') if full else ('wavelet',)
    old=Path(read(OUT/'inputs.json')['archived_short_control'])
    for arm in arms:
        out=OUT/('full_'+arm if full else 'pilot_'+arm)
        out.mkdir()
        command=[sys.executable,'-B',__file__,'train',arm,str(out)]
        launch(command+(['--full'] if full else []),out,'training')
        assert read(out/'verified_initialization.json')==read(old/'verified_initialization.json')
        assert sha(out/'trainer.snapshot.py')==sha(old/'trainer.snapshot.py')
        assert f'Verified iteration {final} loss' in (out/'training.log').read_text()
        path=out/'model'/f'chkpnt{final}.pth'
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
        state,step=torch.load(path,map_location='cpu',weights_only=False)
        assert step==final and all(t.shape[0]==587469 for t in state[1:7])
        write(out/'verification.json',{'optimizer_steps':final-1,'final_iteration':final,
          'gaussians_every_iteration':587469,'checkpoint_sha256':sha(path)})
        launch([sys.executable,'-B',str(OUT/'render_stage4.py'),str(out),'train'],out,'render_train')


if __name__=='__main__':
    main()
