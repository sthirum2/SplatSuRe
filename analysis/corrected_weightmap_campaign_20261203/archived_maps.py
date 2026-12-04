"""Export representative effective weight maps for the verified reused Museum chain."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'visuals' / 'map_samples'
sys.path.insert(0, str(ROOT / 'experiments' / OUT.parent.parent.name))
import campaign as campaign

def main():
    torch.set_num_threads(2)
    c = campaign.c
    preflight = c.read(campaign.OUT / 'preflight.json')
    archived = {int(stage): Path(path) for stage, path in preflight['B'].items()}
    name = next(n for n in preflight['train_names'] if Path(n).stem == '00064')
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in archived:
        protocol = c.read(campaign.current_run(stage) / 'protocol.json')
        spec = protocol['input_manifest']
        _, original, description = c.maps.load_spec(spec['path'], spec['sha256'])
        for i in range(2, stage + 1):
            entry = c.read(archived[i] / 'proxy_maps.json')[name]
            original[i][name] = c.maps.read_original(description[i][name] | entry)
        grids = description[stage][name]['loss_grids']
        sr, _, _ = campaign.combine(original, stage, name, 'B', grids['sr'], grids['lr'])
        Image.fromarray(np.rint(sr.numpy() * 255).astype('uint8')).save(OUT / f'B_stage{stage}_00064_SR.png')
        if stage == 2:
            w1 = original[1][name]
            Image.fromarray(np.rint(w1.numpy() * 255).astype('uint8')).save(OUT / 'shared_stage1_00064_original_W1.png')

if __name__ == '__main__':
    main()
