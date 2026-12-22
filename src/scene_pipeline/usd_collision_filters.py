"""Preserve Alamin's MJCF collision masks in Newton's USD importer."""

from itertools import combinations, product


def expand_mask_groups(stage):
    """Replace Alamin's disjoint robot mask groups with equivalent USD shape pairs.

    Newton 1.5 maps each USD collection to its own positive group, so two
    collections never collide, even when the USD group table permits the pair.
    Ungrouped surfaces such as terrain also lose contact with later groups.
    """
    from pxr import Usd, UsdPhysics

    table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
    paths = table.GetGroups()
    selected = [i for i, path in enumerate(paths)
                if path.GetParentPath().name == 'filters' and path.name.startswith('mask_')]
    if not selected:
        return
    if len(selected) != len(paths):
        raise ValueError("Mixed Alamin mask groups and external collision groups require explicit pair filters")
    members = []
    seen = set()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path in paths:
            group = UsdPhysics.CollisionGroup(stage.GetPrimAtPath(path))
            collection = group.GetCollidersCollectionAPI()
            if group.GetInvertFilteredGroupsAttr().Get() or collection.GetIncludeRootAttr().Get():
                raise ValueError(f"Expected an explicit, non-inverted mask collection at {path}")
            shapes = collection.GetIncludesRel().GetTargets()
            if any(not stage.GetPrimAtPath(s).HasAPI(UsdPhysics.CollisionAPI) for s in shapes) or seen.intersection(shapes):
                raise ValueError(f"Expected disjoint collider paths in {path}")
            members.append(shapes)
            seen.update(shapes)
        for i, shapes in enumerate(members):
            for j in range(i, len(members)):
                if table.IsCollisionEnabled(i, j):
                    continue
                pairs = combinations(shapes, 2) if i == j else product(shapes, members[j])
                for a, b in pairs:
                    api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(a))
                    api.CreateFilteredPairsRel().AddTarget(b)
        for path in paths:
            group = UsdPhysics.CollisionGroup(stage.GetPrimAtPath(path))
            group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([])
