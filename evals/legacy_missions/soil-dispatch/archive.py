"""Build the local capture archive on the simulation host."""
from pathlib import Path
import tarfile
archive=Path('sensor-archive.tar.gz')
trace=Path('agent-calls.jsonl')
if not trace.exists():trace=Path('source/agent-calls.jsonl')
with tarfile.open(archive.with_suffix('.tmp'),'w:gz',compresslevel=2) as t:
    for name in ['sensors','dispatch.mp4','result.json','route-audit.json','metrics.json','replay-events.json','verification.log','credits.txt']:
        t.add(name)
    t.add(trace,arcname='agent-trace.jsonl')
    if Path('soil-playback.npz').is_file():
        for name in ('mission.txt', 'reply.txt', 'playback.npz', 'soil-playback.npz', 'events.json',
                     'scripted-trace.json', 'capture.json', 'material-audit.json', 'load-and-tip.mp4', 'scene/dispatch.xml', 'scene/mixed-seeds.npz',
                     'scene/tipper', 'scene/ground.png', 'scene/terrain.npz', 'scene/field.json'):
            t.add(name)
        for name in ('render.py', 'sensor_archive.py', 'earth_surface.py'):
            t.add(Path(__file__).with_name(name), arcname=name)
        t.add('inicio/src/site/site_classes.py')
        for path in sorted(Path('scene').glob('*.stl')):
            t.add(path)
        for path in sorted(Path('.').glob('camera-*.jpg')):
            t.add(path,arcname='agent-observations/'+path.name)
archive.with_suffix('.tmp').replace(archive)
