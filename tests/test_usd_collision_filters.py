from itertools import combinations

import pytest

pytest.importorskip("pxr.Usd")
from pxr import Usd, UsdGeom, UsdPhysics

from scene_pipeline.usd_collision_filters import expand_mask_groups


def test_newton_preserves_blade_terrain_collision_and_ignores_other_payloads():
    stage = Usd.Stage.CreateInMemory()
    for name in ("ground", "wheel", "blade_a", "blade_b", "blade_c"):
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, "/" + name).GetPrim())
    wheels = UsdPhysics.CollisionGroup.Define(stage, "/Robot/filters/mask_1_1")
    blades = UsdPhysics.CollisionGroup.Define(stage, "/Robot/filters/mask_2_1")
    wheels.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(["/wheel"])
    names = ["/blade_a", "/blade_b", "/blade_c"]
    blades.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(names)
    blades.CreateFilteredGroupsRel().AddTarget(blades.GetPath())
    original = stage.GetRootLayer().ExportToString()

    expand_mask_groups(stage)
    expand_mask_groups(stage)
    excluded = {(str(p.GetPath()), str(target)) for p in stage.Traverse()
                for target in p.GetRelationship("physics:filteredPairs").GetTargets()}
    assert excluded == set(combinations(names, 2))
    assert not blades.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
    assert not wheels.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
    assert stage.GetRootLayer().ExportToString() == original
