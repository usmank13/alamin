"""Check that every rendered RGB/depth/semantic frame exists and that the mass tally balances."""
from pathlib import Path
import json
import subprocess
import numpy as np
from PIL import Image
p=Path('sensors')
meta=json.loads((p/'manifest.json').read_text())
frames=[json.loads(x) for x in (p/'frames.jsonl').read_text().splitlines()]
assert meta['complete'] and (meta['width'],meta['height'],meta['fps'])==(640,480,5)
assert len(frames)==meta['frames'] and np.allclose(np.diff([x['t'] for x in frames]),.2)
assert set(meta['K'])=={'front','rear','left','right','bed','exterior'}
def movie(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,width,height','-of','json',str(path)]))['streams'][0]
for name in meta['K']:
    rgb=movie(p/name/'rgb.mp4')
    assert (rgb['width'],rgb['height'],int(rgb['nb_frames']))==(640,480,len(frames))
    for layer in ('depth','semantic'):
        files=sorted((p/name/layer).glob('*.png'))
        assert [f.name for f in files]==[f'{i:06d}.png' for i in range(len(frames))]
        for i in (0,len(frames)//2,-1):
            with Image.open(files[i]) as im:
                assert im.size==(640,480)
                if layer=='depth':assert np.asarray(im).max()>0
                else:assert im.mode=='P' and 255 not in np.asarray(im)
result=json.loads(Path('result.json').read_text())
assert not any(result['warnings'])
assert abs(result['initial_preload_kg']+result['scooped_into_bed_kg']-result['on_pad_kg']-result['off_pad_and_out_of_bed_kg']-result['remaining_in_bed_kg'])<.05
print('Verified',meta['frames'],'frames per camera and',movie('dispatch.mp4')['nb_frames'],'overview frames')
