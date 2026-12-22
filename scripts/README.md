# Checkout tools

Start with [the installed commands](../README.md). The scripts in this
directory include launchers that other programs import by path, workstation
experiments and utilities for specific datasets. Their paths are preserved
for existing missions. They are outside the Python wheel.

| Work | Entry points | Prerequisites and output |
| --- | --- | --- |
| Setup | `setup_pipeline.sh`, `fetch_robots.py`, `fetch_blender.py` | [Reproduction guide](../docs/running.md) covers downloads and system libraries. |
| Robot software | `run_agent_nav.py` | A matched Rhizome source and host installation. Uses [native mission drive](../docs/agent_navigation.md#native-mission-drive). |
| Farm scenes | `build_two_fields.py`, `build_staggered_fields.py`, `build_localization_courses.py` | See [plots](../docs/two_fields.md) and [localization](../docs/localization.md) for assets. |
| Isaac rover | `run_isaac_weeding.sh`, `isaac_weeding_nodes.py`, `build_transit_fields.py` | Launchers for [native episodes](../docs/agent_evals.md). These need station assets, model packages and native binaries. |
| Construction and forestry | `build_site_yard.py`, `run_isaac_haul.sh`, `run_isaac_forest.sh` | Start from an [eval task definition](../evals/tasks/) to select the machine, scene, seed and scoring. |
| Older mission comparisons | `run_legacy_agent_nav.py`, `run_arm.sh`, `score_run.py`, `replay_video.py` | [Experimental operator](../docs/legacy_navigation.md) and saved rollouts. The shell comparison requires previous mission reports. Choose a fresh run name. |

For a reusable controller, implement the [joint port](../docs/contracts.md)
in your own module. For a scored task use `src/agent_evals/tasks/`. Keep
external build paths, model locations and credentials outside source files.
