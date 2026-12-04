"""Compare each scored native-resolution Museum arm against A and D."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'results'
METRICS = ('SSIM','PSNR','LPIPS','sobel_mae','fine_luma_mae','mid_luma_mae','tone_rgb_mae')

def main():
    rows = json.loads((OUT / 'campaign.json').read_text())['4']
    report = ['# Museum Stage 4', '', '37 matched held-out cameras (00097 excluded), 1959 × 1091.', '',
              '| Arm | ' + ' | '.join(METRICS) + ' | Gaussians |',
              '|---|' + '---:|' * 8]
    for arm in 'ABCDE':
        if arm in rows:
            values = [f"{rows[arm]['aggregate'][key]:.6f}" for key in METRICS]
            report.append('| ' + ' | '.join([arm, *values, f"{rows[arm]['gaussians']:,}"]) + ' |')
    for baseline in ('A', 'D'):
        control = rows[baseline]
        report.extend(['', f'## Paired versus {baseline}', '',
                       'Positive changes favor the listed arm. Counts are wins / losses / ties. PSNR change is in dB.',
                       '', '| Arm | Metric | Mean gain | Relative gain | Cameras |',
                       '|---|---|---:|---:|---|'])
        for arm in 'ABCDE':
            if arm == baseline or arm not in rows:
                continue
            row = rows[arm]
            assert row['camera_metrics'].keys() == control['camera_metrics'].keys()
            assert len(row['camera_metrics']) == 37 and '00097.png' not in row['camera_metrics']
            for key in (*METRICS, 'bottom_rgb_mae', 'border_rgb_mae'):
                polarity = 1 if key in ('SSIM', 'PSNR') else -1
                paired = [polarity*(item[key]-control['camera_metrics'][camera][key])
                          for camera, item in row['camera_metrics'].items()]
                gain = sum(paired) / len(paired)
                relative = f"{gain/control['aggregate'][key]:+.2%}" if key != 'PSNR' else '—'
                counts = ' / '.join(str(sum((g > 0 if i == 0 else g < 0 if i == 1 else g == 0)
                                           for g in paired)) for i in range(3))
                report.append(f'| {arm} | {key} | {gain:+.6f} | {relative} | {counts} |')
    missing = [arm for arm in 'ABCDE' if arm not in rows]
    if missing:
        report.extend(['', 'Stage 4 pending for ' + ', '.join(missing) + '.'])
    (OUT / 'final_comparison.md').write_text('\n'.join(report) + '\n')

if __name__ == '__main__':
    main()
