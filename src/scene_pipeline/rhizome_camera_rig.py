"""Prepare Gen 3 RGB-D streams for the selected Rhizome task."""
import argparse
import json
import os
from pathlib import Path

from .rhizome_task import Task


def prepare(scene, task, profile):
    """Use task-native image formats and separate each device's local SHM tree."""
    nav = task.node('nav_model')['config']
    streams = {f'nav_{position}': (nav, 'nav', position, 'rover')
               for position in nav['cameras']}
    for arm in profile['arms']:
        _, slot, payload = arm['id'].split('_')
        node = task.node('crop_ie_' + slot)['config']
        streams[arm['camera']] = (node, 'crop', slot, 'payload' + payload)

    specs = {c['name']: c for c in scene['rig']['cameras']}
    cameras = []
    endpoints = {}
    rates = set()
    for name, (node, family, slot, device) in streams.items():
        combo = node['camera'][family]['combo']
        if combo['format']['shm'] != 'RGBA_GRAY16_LE':
            raise ValueError(f'Unsupported combo format for {name}')
        rates.add(combo['framerate'])
        size = combo['resolution']['output']
        old = specs[name]
        # The scene's nominal optics are specified by vertical FOV. Preserve it
        # when the native sensor has a different aspect ratio.
        scale = size['height'] / old['height']
        camera = dict(old, **size, modalities=['rgb', 'depth'])
        for key in ('fx', 'fy'):
            camera[key] = old[key] * scale
        for axis, pixels in [('cx', 'width'), ('cy', 'height')]:
            camera[axis] = ((size[pixels] - 1) / 2
                            + (old[axis] - (old[pixels] - 1) / 2) * scale)
        cameras.append(camera)
        root = Path(node['camera']['common']['shm']['combo_stream']).relative_to('/tmp')
        endpoints[name] = str(Path(device) / root / family / slot / 'shm')
    if len(rates) != 1:
        raise ValueError('The shared camera runtime requires one RGB-D capture rate')
    return dict(scene, rig={'cameras': cameras}), dict(cameras=endpoints), rates.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('scene', 'profile', 'rhizome', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--task', required=True)
    args = parser.parse_args()
    original = json.loads(args.scene.read_text())
    scene, bridge, fps = prepare(original, Task(args.rhizome, args.task),
                                 json.loads(args.profile.read_text()))
    stage = (args.scene.parent / scene['stage']).resolve(strict=True)
    scene['stage'] = os.path.relpath(stage, args.output.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('scene', scene), ('camera-bridge', bridge)]:
        (args.output / (name + '.json')).write_text(json.dumps(data, indent=2) + '\n')
    print(f'Prepared {len(bridge["cameras"])} RGB-D streams at {fps} FPS')


if __name__ == '__main__':
    main()
