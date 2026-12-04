"""Summarize unique fit jobs, common input reuse, and effective-map clipping."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'results'
read = lambda path: json.loads(path.read_text())

def main():
    data = read(OUT / 'campaign.json')
    keys = ('training', 'proxy_training', 'StableSR', 'proxy_maps', 'render')
    new_totals = dict.fromkeys(keys, 0.)
    table = [
        '# Fit provenance, cost and clipping',
        '',
        'Time is recorded in seconds for each artifact-producing job. Reused jobs carry their archived timings. The totals count newly executed jobs once. Stage 3 E reuses the Stage 3 D generation and proxy jobs. Effective-map pixel fractions are pooled across all 263 training cameras.',
        '',
        '| Stage | Arm | Fit | SR training | Proxy training | StableSR | Map extraction | Render | Weight=1 | Raw weight>1 |',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for stage, entries in data.items():
        for arm, row in entries.items():
            if stage == '2' and arm in ('D', 'E'):
                continue
            runtime = row['wall_seconds']
            timing_cells = []
            for key in keys:
                shared = stage == '3' and arm == 'E' and key in ('StableSR', 'proxy_training', 'proxy_maps')
                if key in runtime and not shared and not row['reused']:
                    new_totals[key] += runtime[key]
                timing_cells.append('shared D' if shared else f'{runtime[key]:.2f}' if key in runtime else '—')
            weight = row['weight_stats'] or {}
            pixels = [f'{weight[k]:.2%}' if k in weight else '—' for k in ('one', 'strict_clipped')]
            status = 'reused' if row['reused'] else 'new'
            table.append('| ' + ' | '.join([stage, 'D/E' if arm == 'DE' else arm, status, *timing_cells, *pixels]) + ' |')
    table.extend(['', 'New job totals in hours', ''])
    for key, seconds in new_totals.items():
        table.append(f'- {key.replace("_", " ")} {seconds/3600:.3f} h')
    table.append('')
    (OUT / 'runtime_and_clipping.md').write_text('\n'.join(table))

if __name__ == '__main__':
    main()
