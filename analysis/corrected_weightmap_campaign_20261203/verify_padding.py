"""Exercise the exact paired StableSR postprocessing on CPU coordinate ramps."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'experiments/museum_padding_validation_20261201/stage2_all/paired_runner.py'

def main():
    source = ast.parse(RUNNER.read_text())
    for node in ast.walk(source):
        body = getattr(node, 'body', None)
        if not isinstance(body, list):
            continue
        positions = {ast.unparse(n.targets[0]): i for i, n in enumerate(body)
                     if isinstance(n, ast.Assign) and len(n.targets) == 1}
        if 'unpadded_sr' in positions and 'aligned' in positions:
            first = positions['unpadded_sr']
            last = max(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                       and ast.unparse(n.targets[0]) == 'aligned')
            break
    else:
        raise AssertionError('Paired postprocessing statements missing')
    postprocess = compile(ast.Module(body=body[first:last+1], type_ignores=[]), str(RUNNER), 'exec')
    torch.set_num_threads(2)
    for w,h in ((122,68),(245,136),(490,273),(980,546)):
        scale = max(2.,512/min(w,h))
        iw,ih = int(w*scale),int(h*scale)
        padded = iw%32 != 0 or ih%32 != 0
        pw,ph = (32-iw%32,32-ih%32) if padded else (0,0)
        ramp = ((torch.arange(ih,dtype=torch.float32)+.5)/ih).view(1,1,ih,1).expand(1,1,ih,iw)
        frame = F.pad(ramp,(0,pw,0,ph),mode='reflect') if padded else ramp
        scope = dict(F=F,torch=torch,ori_h=ih,ori_w=iw,im_sr=frame,
                     im_lq_bs=frame,upsample_scale=scale,opt=SimpleNamespace(upscale=2),flag_pad=padded)
        exec(postprocess,scope)
        stock,aligned = scope['im_sr'],scope['aligned']
        assert stock.shape == aligned.shape
        if scale == 2:
            np.testing.assert_array_equal(stock,aligned)
        else:
            out_h,out_w = stock.shape[1:3]
            expected = F.interpolate(ramp,size=(out_h,out_w),mode='bicubic',align_corners=False)
            np.testing.assert_array_equal(aligned,expected.clamp(0,1).numpy().transpose(0,2,3,1)*255)
            mid = out_h//2
            offset = float((stock-aligned)[0,mid,out_w//2,0])*out_h/255
            expected_offset = {122:4.53,245:9.03}[w]
            assert abs(offset-expected_offset) < .15 and stock[0,-1,0,0] < aligned[0,-1,0,0]
        print(f'{w}×{h}: verified {stock.shape[2]}×{stock.shape[1]}')

if __name__ == '__main__':
    main()
