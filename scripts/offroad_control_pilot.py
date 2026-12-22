"""Exercise real Rhizome LocalControl with a short prescribed waypoint in a compiled scene."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import wheel_targets
from scene_pipeline.rhizome import RhizomeController
from sim_harness.scene import _read_spec


def read(path):
    return json.loads(path.read_text())


def run(scene, output):
    task = read(scene / 'task.json')
    spawn = read(scene / 'generation.json')['spawn']
    profile = read(scene / 'robot_profile.json')
    bounds = np.array(read(scene / 'manifest.json')['terrain']['bounds_m'])
    _, model, data = compose_robot(_read_spec(scene / 'environment.mjz'), _read_spec(scene / 'robot.mjz'),
                                   profile, spawn, bounds)
    chassis = model.body('element/chassis').id
    motors = [model.actuator('element/' + wheel['id']).id for wheel in profile['wheels']]
    mujoco.mj_forward(model, data)
    start = data.xpos[chassis, :2].copy()
    goal = start + .65 * data.xmat[chassis].reshape(3, 3)[:2, 0]
    output.mkdir(parents=True)
    controller = RhizomeController(dict(waypoints=[dict(xy=goal.tolist())],
                                        parameters=dict(goals_stale_sec=.5)), output, timeout=120)
    velocity = np.zeros(6)
    with (output / 'path.jsonl').open('w') as path:
        try:
            for tick in range(601):
                mujoco.mj_forward(model, data)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, chassis, velocity, 1)
                result = controller.step(float(data.time), data.xpos[chassis], data.xquat[chassis], velocity[3])
                data.ctrl[motors] = wheel_targets(profile, *result['twist'])[0]
                if tick % 10 == 0:
                    row = dict(t=round(float(data.time), 4), xy=data.xpos[chassis,:2].tolist(),
                               forward_mps=float(velocity[3]), twist=result['twist'])
                    path.write(json.dumps(row) + '\n')
                if tick != 600:
                    mujoco.mj_step(model, data, nstep=round(.01 / model.opt.timestep))
        finally:
            controller.close()
    error = float(np.linalg.norm(goal - data.xpos[chassis, :2]))
    reached = (error < .2 and abs(velocity[3]) < .08 and not any(data.warning.number)
               and np.linalg.norm(result['twist']) < .001)
    record = dict(id=task['id'], seed=task['seed'], native_pilot_pass=bool(reached), goal_xy=goal.tolist(),
                  final_error_m=error, displacement_m=float(np.linalg.norm(start-data.xpos[chassis,:2])),
                  final_forward_mps=float(velocity[3]), final_command=result['twist'],
                  warnings=data.warning.number.tolist(), duration_s=round(float(data.time), 3),
                  scope='Prescribed 0.65m forward waypoint with measured simulator pose and speed feedback')
    (output / 'pilot.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.scene, args.output)
