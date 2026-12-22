"""site_19 taxonomy for the construction-site sim (class ids, names, display palette). bpy-free."""

# id: (name, rgb)
SITE_19 = {
    0: ("sky", (70, 130, 180)),
    1: ("haul_road", (128, 64, 128)),
    2: ("rough_ground", (190, 153, 112)),
    3: ("mud_rut", (120, 72, 0)),
    4: ("standing_water", (0, 170, 255)),
    5: ("berm_slope", (150, 120, 90)),
    6: ("stockpile", (210, 180, 60)),
    7: ("trench_excavation", (60, 0, 90)),
    8: ("edge_dropoff", (255, 0, 128)),
    9: ("vegetation_terrain_bg", (40, 110, 40)),
    10: ("person", (255, 0, 0)),
    11: ("heavy_machine", (255, 160, 0)),
    12: ("light_vehicle", (0, 0, 230)),
    13: ("cone_delineator", (255, 255, 0)),
    14: ("barrier_fence", (0, 255, 255)),
    15: ("material_stack", (170, 0, 255)),
    16: ("debris_rock", (255, 255, 255)),
    17: ("structure", (100, 100, 100)),
    18: ("ego_vehicle", (0, 0, 0)),
}
NAMES = {k: v[0] for k, v in SITE_19.items()}
ID = {v[0]: k for k, v in SITE_19.items()}
DRIVABLE, CAUTION = (1, 2), (3, 4)
DYNAMIC = (10, 11, 12)
INSTANCE_CLASSES = tuple(range(10, 18))
FIRST_INSTANCE_ID = 32  # render ids below this are terrain class ids


def palette_array():
    import numpy as np
    pal = np.zeros((256, 3), np.uint8)
    for k, (_, rgb) in SITE_19.items():
        pal[k] = rgb
    return pal
