"""Locate a loose galvanized bar and the two yellow station collars in the chassis frame."""
import math
import numpy as np

from sensed_rebar_vision import RADIUS, _fit, _record, _samples, _verify_ends
from sensed_rebar_vision import observation_jpeg as _observation_jpeg


def _local_frame(frame):
    """Back-project optical depth through the calibrated body-mounted camera."""
    return dict(frame, T_world_camera=np.linalg.solve(frame["T_world_base"], frame["T_world_camera"]))


def _collars(points, colors):
    red,green,blue=colors.T
    yellow=(red>1.75*blue+20)&(green>1.70*blue+20)&(green>.72*red)&(red>80)
    yellow_points=points[yellow]
    if len(yellow_points)<16:
        return []
    # Both gauges are short sleeves on parallel rails. The space between the
    # two point clusters is much wider than the diameter of either sleeve.
    by_y=yellow_points[np.argsort(yellow_points[:,1])]
    groups=np.split(by_y,np.flatnonzero(np.diff(by_y[:,1])>.10)+1)
    collars=[]
    for group in groups:
        if len(group)<8:
            continue
        low,high=np.percentile(group,[5,95],axis=0)
        if not (.006<high[0]-low[0]<.040 and high[1]-low[1]<.028 and high[2]-low[2]<.025):
            continue
        center=np.median(group,axis=0)
        center[0]=.5*(low[0]+high[0])
        collars.append(dict(xyz_m=center.tolist(),reference_type="yellow_rail_collar",
                            inlier_pixels=len(group),observed_length_m=float(high[0]-low[0]),
                            axis_xy=[1.,0.],observed_center_m=center.tolist()))
    return collars


def observe_mobile_rebar(frame):
    """Return current-bay observations in metres, without using task or body IDs."""
    local=_local_frame(frame)
    pts,normals,colors=_samples(local)
    red,green,blue=colors.T
    # Stock is galvanized, including after transfer. Warm transverse bars are
    # already part of the mat and must not be selected as loose stock.
    gray=(blue>=red-3)&(green>=red-3)&(colors.max(axis=1)-colors.min(axis=1)<42)&(colors.mean(axis=1)>38)
    fit=_fit(pts[gray&(abs(normals[:,1])<.47)],1,.60)
    bar=None
    if fit is not None and _verify_ends(fit,local,.60):
        bar=_record(fit,np.arctan2(-fit["axis"][0],fit["axis"][1]))
    supports=_collars(pts,colors)
    target=None
    phase="unresolved"
    if len(supports)==2:
        a,b=np.array([s["xyz_m"] for s in supports])
        delta=b-a
        spacing=np.linalg.norm(delta[:2])
        yaw=math.atan2(-delta[0],delta[1])
        if .32<spacing<.53 and abs(delta[2])<.014 and abs(yaw)<math.radians(25):
            center=(a+b)/2
            center[2]+=2*RADIUS
            target={"xyz_m":center.tolist(),"yaw_rad":yaw,"support_spacing_m":float(spacing),
                    "reference_type":"paired_visible_rail_collars"}
            if bar:
                dx,dy,dz=np.array(bar["xyz_m"])-center
                if np.hypot(dx,dy)<.035 and abs(dz)<.015:
                    phase="at_support_marks"
                elif dx>.105 and abs(dy)<.15 and .035<dz<.085:
                    phase="at_stock_rack"
                elif dz>.085:
                    phase="above_fixtures"
    return dict(bar=bar, supports=supports, target=target, observed_bar_region=phase,
                rack_bar=bar if phase=="at_stock_rack" else None,
                placed_bar=bar if phase=="at_support_marks" else None,
                frame="chassis ground frame: +X forward, +Y left, +Z up",
                yaw_convention="radians about +Z; zero bar axis is +Y")


def observation_jpeg(frame, estimate):
    return _observation_jpeg(_local_frame(frame),estimate)
