"""scene_pipeline.shm_sweep: only shmpipe segments of dead owners, open by no one."""

import os

from scene_pipeline import shm_sweep


def test_only_dead_owners_segments_are_selected():
    names = ["shmpipe.100.    0", "shmpipe.100.    1", "shmpipe.200.    0", "shmpipe.300.   12",
             "shmpipe.x.0", "other.400.0", "shmpipe.400"]
    assert shm_sweep.stale(names, {200}) == ["shmpipe.100.    0", "shmpipe.100.    1", "shmpipe.300.   12"]
    assert shm_sweep.stale(names, lambda pid: pid != 300) == ["shmpipe.300.   12"]


def test_a_segment_still_open_is_kept_whatever_its_owner():
    names = ["shmpipe.100.    0", "shmpipe.100.    1"]
    assert shm_sweep.stale(names, set(), in_use={"shmpipe.100.    1"}) == ["shmpipe.100.    0"]


def test_sweep_removes_only_the_stale_files(tmp_path):
    live = f"shmpipe.{os.getpid()}.    0"
    dead = "shmpipe.999999999.    3"  # above any pid_max
    for name in (live, dead, "unrelated"):
        (tmp_path / name).write_bytes(b"x")
    held = (tmp_path / "shmpipe.999999998.    0")
    held.write_bytes(b"x")
    with held.open("rb"):  # open by this live process: kept though its owner is gone
        assert shm_sweep.sweep(tmp_path) == [dead]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([live, "unrelated", held.name])
