"""Index completed runs, archived references and local source fingerprints."""
from hashlib import sha256
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
EXP = ROOT / 'experiments' / OUT.name

def read(path):
    return json.loads(path.read_text())

def record(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'sha256': digest.hexdigest()}

def main():
    scores = read(OUT / 'results' / 'campaign.json')
    preflight = read(EXP / 'preflight.json')
    sources = [
        EXP / 'campaign.py', EXP / 'run.sh',
        OUT / 'evaluate.py', OUT / 'present.py', OUT / 'archived_maps.py', OUT / 'detail.py',
        ROOT / 'src' / 'metrics.py', ROOT / 'src' / 'render.py',
        ROOT / 'src' / 'train_lr.py', ROOT / 'src' / 'weight_maps.py',
        ROOT / 'experiments' / 'dual_weight_v1' / 'losses.py',
        EXP.parent / 'museum_padding_end_to_end_20261202' / 'downstream.py',
        EXP.parent / 'museum_padding_full_validation_20261201' / 'chain.py',
    ]
    manifest = {'preflight': record(EXP / 'preflight.json'), 'sources': [record(p) for p in sources], 'stages': {}}
    files = ('checkpoint.json', 'protocol.json', 'target_manifest.json', 'paired_runner.py',
             'generation.command.json', 'proxy_maps.json', 'trainer.snapshot.py',
             'initialization.json', 'training.command.json', 'render.command.json',
             'weight_stats.json')
    for stage, entries in scores.items():
        data = manifest['stages'][stage] = {}
        for arm, entry in entries.items():
            if stage == '2' and arm in ('D', 'E'):
                data[arm] = {'alias': 'DE'}
                continue
            path = Path(entry['lineage_folder'])
            attestations = {name: record(path / name) for name in files if (path / name).is_file()}
            if 'generation.command.json' in attestations:
                argv = read(path / 'generation.command.json')['argv']
                source = Path(argv[2])
                if source.is_file():
                    attestations['StableSR_source'] = record(source)
            if stage == '2' and not entry['reused']:
                path_b = Path(preflight['B']['2'])
                shared = {name: record(path_b / name) for name in
                          ('target_manifest.json', 'proxy_maps.json', 'paired_runner.py')}
                attestations['shared_corrected_early_inputs'] = shared
            data[arm] = {key: entry[key] for key in
                         ('reused', 'gt', 'renders', 'checkpoint', 'wall_seconds', 'lineage_folder')}
            data[arm]['attestations'] = attestations
    (OUT / 'results' / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

if __name__ == '__main__':
    main()
