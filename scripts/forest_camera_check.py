"""Render and audit all five forestry sensors on a flat ground target and obstacle posts."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene_pipeline.agriculture import compose_robot


def check(robot):
    p = json.loads((robot / "robot_profile.json").read_text())
    field = mj.MjSpec.from_string("""<mujoco>
      <option integrator="implicitfast"/>
      <asset><texture name="tile" type="2d" builtin="checker" width="128" height="128" rgb1=".34 .31 .22" rgb2=".41 .40 .30"/>
      <material name="land" texture="tile" texrepeat="30 30" texuniform="true"/></asset>
      <worldbody><light pos="2 -3 8" type="directional" dir="-.3 .35 -.9"/>
      <geom name="terrain" type="plane" size="20 20 .1" material="land"/></worldbody>
      </mujoco>""")
    posts = {
        "fore": [5, 0, 1.2],
        "port": [0, 3.0, 1.2],
        "starboard": [0, -3.0, 1.2],
        "aft": [-4, 0, 1.2],
        "near_head": [2.98, 0.15, 0.15],
    }
    for i, (key, pos) in enumerate(posts.items()):
        field.worldbody.add_geom(
            name=key,
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=pos,
            size=[0.065 if key == "near_head" else 0.095, pos[2], 0],
            contype=0,
            conaffinity=0,
            rgba=[0.86 - i * 0.10, 0.33 + i * 0.10, 0.13, 1],
        )
    _, m, d = compose_robot(
        field,
        mj.MjSpec.from_zip(str(robot / "robot.mjz")),
        p,
        {},
        np.array([[-20.0, -20.0], [20.0, 20.0]]),
    )
    mj.mj_step(m, d, nstep=500)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    width, height = 400, 250
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    summary = {}
    panels = Image.new("RGB", (1200, 560), (22, 32, 29))
    draw = ImageDraw.Draw(panels)
    expected = dict(
        nav_front="fore",
        nav_left="port",
        nav_right="starboard",
        nav_rear="aft",
        tool_head="near_head",
    )
    with mj.Renderer(m, height, width) as render:
        for i, (camera, expected_post) in enumerate(expected.items()):
            render.update_scene(d, camera="element/" + camera, scene_option=opt)
            rgb = render.render().copy()
            render.enable_depth_rendering()
            depth = render.render().copy()
            render.disable_depth_rendering()
            render.enable_segmentation_rendering()
            seg = render.render().copy()
            render.disable_segmentation_rendering()
            valid = seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
            ids = seg[:, :, 0]
            counts = {
                key: int(np.count_nonzero(valid & (ids == m.geom(key).id)))
                for key in posts
            }
            self_ids = [
                j for j in range(m.ngeom) if m.geom(j).name.startswith("element/")
            ]
            nself = np.count_nonzero(valid & np.isin(ids, self_ids)) / ids.size
            med = (
                float(np.median(depth[valid & (ids == m.geom(expected_post).id)]))
                if counts[expected_post]
                else 0.0
            )
            if counts[expected_post] < 30 or med <= 0 or not np.isfinite(depth).all():
                raise ValueError(f"{camera} failed {counts}, {med}")
            summary[camera] = dict(
                reference_object=expected_post,
                reference_object_pixels=counts[expected_post],
                median_reference_depth_m=med,
                vehicle_image_fraction=float(nself),
                all_visible_posts=counts,
            )
            col, row = i % 3, i // 3
            panels.paste(Image.fromarray(rgb), (col * width, row * 280))
            draw.text(
                (col * width + 8, row * 280 + 253),
                f'{camera}   ·   {p["cameras"][camera]["fovy_deg"]}° vertical',
                font=font,
                fill="#eeeeeb",
            )
        cam = mj.MjvCamera()
        cam.lookat[:] = d.body("element/chassis").xpos + [0.30, 0, 0.12]
        cam.azimuth = 145
        cam.elevation = -17
        cam.distance = 5.9
        render.update_scene(d, camera=cam, scene_option=opt)
        panels.paste(Image.fromarray(render.render()), (800, 280))
        draw.text((808, 533), "External reference view", font=font, fill="#eeeeeb")
    panels.save(robot / "camera_check.jpg", quality=92)
    # Ground projection along vehicle centreline and side normals. Visibility
    # includes chassis/implement occlusion; static mesh replacement may change it.
    occ = np.array([0, 1, 1, 0, 0, 0], np.uint8)

    def visible(point, cam):
        i = m.camera("element/" + cam).id
        ori = d.cam_xpos[i]
        direction = point - ori
        cv = d.cam_xmat[i].reshape(3, 3).T @ direction
        tan = np.tan(np.deg2rad(m.cam_fovy[i] / 2))
        z = -cv[2]
        if z <= 0 or abs(cv[0]) > z * tan * width / height or abs(cv[1]) > z * tan:
            return False
        length = np.linalg.norm(direction)
        geom = np.array([-1], np.int32)
        dist = mj.mj_ray(m, d, ori, direction / length, occ, 1, -1, geom)
        return dist < 0 or dist >= length - 0.03

    lines = {
        "forward": (2.552, 0, 1, 0),
        "rear": (-1.498, 0, -1, 0),
        "left": (0, 0.888, 0, 1),
        "right": (0, -0.888, 0, -1),
    }
    margins = {}
    for side, (x, y, dx, dy) in lines.items():
        for off in np.arange(0, 5, 0.025):
            point = np.array([x + dx * off, y + dy * off, 0.025])
            cameras = [cam for cam in expected if visible(point, cam)]
            if cameras:
                margins[side] = dict(
                    first_visible_m_from_footprint=round(float(off), 3), cameras=cameras
                )
                break
    report = dict(
        image_size=[width, height],
        per_camera=summary,
        ground_probe_height_m=0.025,
        axis_ground_blind_strips=margins,
        caveat="Measured only along four axes in a level target scene. The housing, roots under the drum and ground underneath the carrier are occluded; vegetation and terrain can add occlusions.",
    )
    (robot / "camera_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", type=Path)
    check(parser.parse_args().robot)
