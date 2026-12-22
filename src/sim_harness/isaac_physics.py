"""Isaac Sim 6 physics access for a single registry-selected articulation."""

import numpy as np


class PhysicsWorld:
    def __init__(self, manager):
        self.manager = manager
        import usdrt
        from isaacsim.core.experimental.utils.stage import get_current_stage
        stage = get_current_stage(backend="fabric")
        self.fabric = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            stage.GetFabricId(), stage.GetStageIdAsStageId()
        )

    def camera_pose(self, camera):
        import usdrt
        matrix = self.fabric.get_world_xform(usdrt.Sdf.Path(str(camera.GetPath())))
        return np.asarray(matrix, dtype=float).T.copy()

    @property
    def current_time(self):
        return self.manager.get_simulation_time()

    # Fabric carries the physics poses to the renderer. Updated after every step unless
    # `fabric_each_step` is cleared, in which case `sync()` brings it up to date and the
    # camera adapter calls it before each render.
    fabric_each_step = True

    def step(self, render=False):
        self.manager.step(update_fabric=self.fabric_each_step)

    def sync(self):
        if not self.fabric_each_step:
            import omni.physxfabric
            omni.physxfabric.get_physx_fabric_interface().update(self.manager.get_simulation_time(),
                                                                 self.manager.get_physics_dt())


class TensorPort:
    """One articulation's joint state, root pose, efforts and position targets on the
    CPU physics tensors, as NumPy. Angles in radians, efforts in N m, pose as
    (xyz, quaternion wxyz) like ArticulationIO.get_world_pose."""

    def __init__(self, view):
        import warp as wp
        self.wp = wp
        self.tensor = view._physics_articulation_view
        device = self.tensor.get_dof_velocities().device
        if not device.is_cpu:
            raise RuntimeError("TensorPort expects the CPU physics pipeline")
        self.rows = wp.array([0], dtype=wp.int32, device=device)
        self.efforts = wp.zeros((1, view.num_dofs), dtype=wp.float32, device=device)
        self.targets = wp.clone(self.tensor.get_dof_position_targets())
        # The same root pose as the wrapper reports, or the port is not a drop-in.
        xyz, quat = (a.numpy()[0] for a in view.get_world_poses())
        mine = self.root_pose()
        if not (np.allclose(mine[0], xyz, atol=1e-5) and np.allclose(np.abs(mine[1]), np.abs(quat), atol=1e-5)):
            raise RuntimeError("Tensor root pose differs from the articulation's world pose")

    def positions(self, ids):
        return self.tensor.get_dof_positions().numpy()[0, ids]

    def velocities(self, ids):
        return self.tensor.get_dof_velocities().numpy()[0, ids]

    def root_pose(self):
        t = self.tensor.get_root_transforms().numpy()[0]
        return t[:3].copy(), np.array([t[6], t[3], t[4], t[5]])

    def set_efforts(self, ids, values):
        self.efforts.numpy()[0, ids] = values
        self.tensor.set_dof_actuation_forces(self.efforts, self.rows)

    def set_position_targets(self, ids, values):
        self.targets.numpy()[0, ids] = values
        self.tensor.set_dof_position_targets(self.targets, self.rows)


class ArticulationIO:
    def __init__(self, path):
        from isaacsim.core.experimental.prims import Articulation
        self.path = path
        self.view = Articulation(path)

    def get_dof_index(self, name):
        return self.view.dof_names.index(name)

    def get_joint_positions(self, *, joint_indices):
        return self.view.get_dof_positions(dof_indices=joint_indices).numpy()[0]

    def get_joint_velocities(self, *, joint_indices):
        return self.view.get_dof_velocities(dof_indices=joint_indices).numpy()[0]

    def set_targets(self, wheel_ids, rates, arm_ids, angles):
        self.view.set_dof_velocity_targets(np.asarray(rates).reshape(1, -1), dof_indices=wheel_ids)
        self.view.set_dof_position_targets(np.asarray(angles).reshape(1, -1), dof_indices=arm_ids)

    def set_joint_efforts(self, values, *, joint_indices):
        self.view.set_dof_efforts(np.asarray(values).reshape(1, -1), dof_indices=joint_indices)

    def port(self):
        """Direct reads and writes on the physics tensor view, for the run loop's per-step
        path: the wrapper's index and device handling costs about as much as a physics step."""
        return TensorPort(self.view)

    def get_world_pose(self):
        return tuple(a.numpy()[0] for a in self.view.get_world_poses())

    def link_reader(self, names):
        from isaacsim.core.simulation_manager import SimulationManager
        ids = self.view.get_link_indices(names).numpy()
        sim = SimulationManager.get_physics_simulation_view()
        tensor = sim.create_articulation_view(self.path)
        return lambda: tensor.get_link_transforms().numpy()[0, ids]


def apply_physics(stage, config):
    """Author the manifest's `physics` block on the open stage before play. Every key is
    optional; an absent key leaves the stage as built.

      wheels                 body names (keys of `parents`) the wheel keys act on
      wheel_collider         "sphere" | "capsule" | "cylinder": replace each wheel's collider
                             (radius and width from the built cylinder)
      wheel_damping          wheel velocity-drive gain, N m s/rad
      wheel_max_torque       wheel drive torque limit, N m
      friction               [static, dynamic] of every physics material
      friction_combine       "average" | "min" | "multiply" | "max"
      solver                 "TGS" | "PGS"
      position_iterations, velocity_iterations   on the articulation root
      scene, materials       {attribute name: value} authored on the physics scene / on every
                             physics material (PhysX schema attributes, e.g.
                             "physxScene:enableExternalForcesEveryIteration")
      settings               {carb setting path: value}, set before physics starts
    """
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

    def author(prim, attributes):
        for name, value in attributes.items():
            kind = (Sdf.ValueTypeNames.Bool if isinstance(value, bool) else Sdf.ValueTypeNames.Int
                    if isinstance(value, int) else Sdf.ValueTypeNames.Float if isinstance(value, float)
                    else Sdf.ValueTypeNames.Token)
            attribute = prim.GetAttribute(name)
            (attribute if attribute else prim.CreateAttribute(name, kind)).Set(value)

    tune = config.get("physics") or {}
    if not tune:
        return
    import carb

    for key, value in (tune.get("settings") or {}).items():
        carb.settings.get_settings().set(key, value)
    scene = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    if tune.get("scene"):
        PhysxSchema.PhysxSceneAPI.Apply(scene)
        author(scene, tune["scene"])
    if tune.get("materials"):
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.MaterialAPI):
                PhysxSchema.PhysxMaterialAPI.Apply(prim)
                author(prim, tune["materials"])
    if "solver" in tune:
        PhysxSchema.PhysxSceneAPI.Apply(scene).CreateSolverTypeAttr(tune["solver"])
    root = stage.GetPrimAtPath(config["articulation"])
    if "position_iterations" in tune or "velocity_iterations" in tune:
        api = PhysxSchema.PhysxArticulationAPI.Apply(root)
        if "position_iterations" in tune:
            api.CreateSolverPositionIterationCountAttr(int(tune["position_iterations"]))
        if "velocity_iterations" in tune:
            api.CreateSolverVelocityIterationCountAttr(int(tune["velocity_iterations"]))
    if "friction" in tune or "friction_combine" in tune:
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.MaterialAPI):
                continue
            if "friction" in tune:
                static, dynamic = tune["friction"]
                material = UsdPhysics.MaterialAPI(prim)
                material.CreateStaticFrictionAttr(float(static))
                material.CreateDynamicFrictionAttr(float(dynamic))
            if "friction_combine" in tune:
                PhysxSchema.PhysxMaterialAPI.Apply(prim).CreateFrictionCombineModeAttr(tune["friction_combine"])
    for name in tune.get("wheels", ()):
        body = stage.GetPrimAtPath(config["parents"][name])
        joint = stage.GetPrimAtPath(config["joint_paths"]["element/" + name])
        drive = UsdPhysics.DriveAPI.Get(joint, "angular")
        if "wheel_damping" in tune:  # USD angular drives are per degree
            drive.GetDampingAttr().Set(float(np.radians(tune["wheel_damping"])))
        if "wheel_max_torque" in tune:
            drive.GetMaxForceAttr().Set(float(tune["wheel_max_torque"]))
        shape = tune.get("wheel_collider", "cylinder")
        if shape == "cylinder":
            continue
        built = [c for c in body.GetChildren() if c.IsA(UsdGeom.Cylinder) and c.HasAPI(UsdPhysics.CollisionAPI)]
        if len(built) != 1:
            raise ValueError(f"{name}: expected one cylinder collider, found {len(built)}")
        old = UsdGeom.Cylinder(built[0])
        radius, width, axis = old.GetRadiusAttr().Get(), old.GetHeightAttr().Get(), old.GetAxisAttr().Get()
        material = UsdShade.MaterialBindingAPI(built[0]).GetDirectBinding(materialPurpose="physics").GetMaterial()
        UsdPhysics.CollisionAPI(built[0]).GetCollisionEnabledAttr().Set(False)
        path = body.GetPath().AppendChild("wheel_contact")
        if shape == "sphere":
            new = UsdGeom.Sphere.Define(stage, path)
            new.CreateRadiusAttr(radius)
        elif shape == "capsule":
            # A tyre's rounded section: the tread radius at the wheel's mid-plane, the same width.
            new = UsdGeom.Capsule.Define(stage, path)
            new.CreateRadiusAttr(radius)
            new.CreateHeightAttr(1e-4)
            new.CreateAxisAttr(axis)
        else:
            raise ValueError(f"Unknown wheel collider {shape!r}")
        for op in UsdGeom.Xformable(built[0]).GetOrderedXformOps():
            UsdGeom.Xformable(new).AddXformOp(op.GetOpType(), op.GetPrecision()).Set(op.Get())
        UsdGeom.Imageable(new).CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(new.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(new.GetPrim()).Bind(material, materialPurpose="physics")


def start(config, backend, resources, motors, imu, duration_s=None):
    from isaacsim.core.experimental.utils import app
    from isaacsim.core.simulation_manager import SimulationManager as manager
    import omni.kit.app
    import omni.usd
    from pxr import Usd, UsdPhysics

    if backend == "newton":
        extensions = omni.kit.app.get_app().get_extension_manager()
        for name in ("isaacsim.physics.newton", "isaacsim.physics.newton.tensors"):
            extensions.set_extension_enabled_immediate(name, True)
    if manager.get_active_physics_engine() != backend and not manager.switch_physics_engine(backend):
        raise RuntimeError(f"Failed to activate Isaac physics engine {backend!r}")
    if manager.get_active_physics_engine() != backend:
        raise RuntimeError(f"Isaac reports {manager.get_active_physics_engine()!r}, expected {backend!r}")
    stage = omni.usd.get_context().get_stage()
    dt = config["timestep_s"]
    if backend == "physx":
        apply_physics(stage, config)
    if duration_s and stage.GetEndTimeCode() <= stage.GetStartTimeCode():
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.SetEndTimeCode(stage.GetStartTimeCode() + np.ceil((duration_s + dt) * stage.GetTimeCodesPerSecond()))
    if backend == "newton":
        from scene_pipeline.usd_collision_filters import expand_mask_groups
        expand_mask_groups(stage)
        from isaacsim.core.simulation_manager.impl.mjc_scene import NewtonMjcScene
        scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1:
            raise ValueError("Newton runtime requires one USD Physics scene")
        NewtonMjcScene(str(scenes[0].GetPath())).set_dt(dt)
    sensor = None
    if imu:
        from isaacsim.sensors.experimental.physics import IMU, IMUSensor
        path = config["parents"][imu["parent"]] + "/AlaminIMU"
        sensor = IMUSensor(IMU.create(path, translations=[imu.get("translation", [0, 0, 0])]))
    manager.setup_simulation(dt=dt, device="cuda:0" if backend == "newton" else "cpu")
    if backend == "physx":
        manager.enable_fabric(True)
    app.play()
    resources.callback(app.stop)
    manager.initialize_physics()
    if manager.get_physics_simulation_view() is None:
        raise RuntimeError(f"{backend} did not initialize its physics tensor view")
    world = PhysicsWorld(manager)
    art = ArticulationIO(config["articulation"]) if motors else None
    return world, art, sensor
