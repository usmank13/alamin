"""Read the optional camera optics accompanying an Inicio simulation bundle."""
from sim_harness.camera_rig import CameraRig, CameraSpec


def bundle_rig(cameras):
    specs = []
    for name, camera in cameras.items():
        optics = camera['optics']
        width, height = optics.get('resolution_x', 640), optics.get('resolution_y', 480)
        # Blender HORIZONTAL fit uses square pixels and sensor width; older bundle
        # fixtures omitted fit and used the vertical aperture in the MuJoCo build.
        if optics.get('sensor_fit') == 'HORIZONTAL':
            focal = width * optics['lens_mm'] / optics['sensor_width_mm']
        else:
            focal = height * optics['lens_mm'] / optics['sensor_height_mm']
        w, x, y, z = camera['quaternion_wxyz']
        specs.append(CameraSpec(name, width, height, focal, focal, (width-1)/2, (height-1)/2,
                                parent='chassis', position=camera['position_m'],
                                quaternion_wxyz=(-x, w, z, -y), modalities=('rgb','depth','semantic')))
    return CameraRig(tuple(specs))




def bundle_palette(bundle):
    """Inicio v1 seg/seg_classes ordering and const/viz_colors display colors."""
    colors = [(0,0,0),(255,0,0),(0,255,0),(0,255,255),(255,255,255),
              (255,255,0),(255,0,255),(0,0,255),(0,128,128),(255,155,0)]
    palette = {int(idx):(name,colors[int(idx)]) for idx,name in bundle['class_names'].items()}
    palette[255] = ('unmapped',(255,0,160))
    return palette
