---
venue: ICRA
year: 2025
repo: jrcuaranv__nbv_planning
url: https://github.com/jrcuaranv/nbv_planning
commit: 993e731
paper: Active Semantic Mapping with Mobile Manipulator in Horticultural Environments
languages: Python (planner), C++ (semantic OctoMap in the companion repository)
ros: ROS 1 Noetic, Gazebo 11
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/demo.launch, docker/ablation_node.py, docker/check_results.py, docker/paper_fig6.csv
base_image: "osrf/ros:noetic-desktop-full"
gpu_required: "no"
data: bundled (Gazebo plant models and ground-truth fruit point clouds)
demo: "Fig. 6 study in Gazebo: free-moving camera, six pepper plants, 30 views per plant, one start pose; the full protocol has ten start poses"
run_command: docker build -t osrr/jrcuaranv__nbv_planning:demo . && docker run --rm osrr/jrcuaranv__nbv_planning:demo
result: partial
result_detail: "Fig. 6 only. Full protocol, OSAMCEP without noise, 60 runs: final coverage 0.976 (paper 0.996), 80 % coverage at view 5 (paper 5), final entropy 172.6 Sh (paper 142.5), which misses our fixed 20 % limit of 171.0, so FAIL. 1 of 60 runs got stuck at 1.9 % coverage because the planner keeps the fruit clusters of the previous plant; the other 59 give 0.992 and 155.3 Sh (post hoc). With noise, 24 runs per metric: OSAMCEP 0.752, RS 0.935, MI 0.901, so the paper's ranking fails, because 5 OSAMCEP runs got stuck the same way; over start poses 3, 6 and 9 (post hoc) 80 % is reached at view 9, 11 and 17 (paper 11, 12 and 18). The default demo (one start pose) prints FAIL for the same reason. Not released: robot pipeline (Fig. 3-4), sampling baselines (Fig. 5), real robot."
fixes: "CMake 3.22 from pip, because SSMI-Mapping needs 3.19 or later and Ubuntu 20.04 has 3.16; companion repository pinned to bb9e00c; nanoflann 1.4.3 built from source; numpy 1.23.5, scipy 1.10.1 and scikit-learn 1.3.2 pinned; ROS apt source moved to packages.ros.org; hard-coded data_dir and save_path set in the launch file; no RViz and no Gazebo window, Xvfb with software rendering; planner waits for the first camera images"
image_size: 5.1 GB
build_minutes: 2
work_minutes: 205
date: "2026-12-22"
---

## Summary

Partial. The repository holds the paper's simulation study with a free-moving camera (Section IV-B,
Fig. 6). It runs headless on CPU with the authors' plants, metrics and evaluation, and the curves are
close to the paper's. The pass criterion fixed beforehand is still missed: the final entropy is
172.6 Sh, and the limit was 171.0 Sh (paper 142.5 Sh + 20 %).

The main finding is a defect in the planner. It never clears its list of fruit clusters when it
moves to a new plant. If the first view of the new plant yields no cluster, the camera goes back to
the previous plant and the run never maps the new one. This happened in 1 of 60 runs without
segmentation noise and in 5 of 24 with noise.

## Repository

- `scripts/nbv_planner.py` moves a Gazebo camera, segments the image by colour, scores 50 candidate
  views per fruit cluster and executes the best one of each cluster.
- `scripts/utils_nbv_planning/utils_active_mapping.py` has the seven information gain metrics of Fig. 6.
- The mapper is a second repository, `jrcuaranv/SSMI-agriculture` (package `semantic_octomap`).
- Not included: the Husky/UR3 pipeline and frontier baseline (Fig. 3 and 4), the dense and sparse
  sampling baselines (Fig. 5), and the real-robot code.

## Steps

1. Read arXiv 2412.10515v1. The results are plots only. The curves of Fig. 6 are vector graphics, so
   their values were read from the PDF, calibrated on the grid lines, into `docker/paper_fig6.csv`.
2. Fixed the criteria before the first run:
   - OSAMCEP (the paper's metric) without noise, mean over six plants, 30 views: final coverage within
     0.05 of 0.996; final entropy within 20 % of 142.5 Sh; 80 % coverage within 2 views of view 5.
   - Secondary, with noise: OSAMCEP reaches 80 % in no more views than RS and MI, and within 3 views
     of the paper (view 11).
3. First build failed in CMake: `add_library INTERFACE library requires no source arguments`
   (`SSMI-Mapping/CMakeLists.txt:68`). This needs CMake 3.19 or later; Ubuntu 20.04, the README's
   system, has 3.16. CMake 3.22.6 from pip fixes it. The build uses `-j3` and Release mode.
4. First run crashed: `TypeError: ufunc 'isnan' not supported for the input types`. The planner used
   the depth image before Gazebo had published one. The README starts the three launch files by hand;
   the demo starts all together, so `docker/ablation_node.py` waits for the first images.
5. One plant (3) from start pose 0 then ran to the end: coverage 0.995.
6. Default demo, six plants from start pose 0: FAIL, coverage 0.834, entropy 325.1 Sh.
7. Full protocol, six plants and ten start poses (60 runs, 78 minutes): FAIL on entropy only.
8. Looked for the cause. Plant 7 from pose 0 stays at 1.9 % coverage and 1194.2 Sh for all 30 views.
   Its saved map starts at x = 8.8 m; plant 6 stands at 9 m and plant 7 at 12 m, so the camera had
   returned to plant 6. `callback_semantic_centroids` replaces `sem_centroids` only when new clusters
   arrive, and nothing resets it between runs.
   Direct test on plant 7, pose 0: as the first run (after the warm-up at plant 3) it ends at 0.019;
   straight after another run on plant 7 it ends at 0.990.
9. Noisy segmentation (30 % wrong labels), OSAMCEP, RS and MI, start poses 0, 3, 6 and 9 (72 runs).
   The number of poses was chosen before the run to limit its time.
10. Added a line to `check_results.py` that counts runs ending below 50 % coverage. It does not change
    the verdict.
11. Reran the default demo on the final image: same numbers as in step 6.

All containers ran with three CPU cores and without a GPU, on a shared computer, so the times are only
indicative.

## Result

Without noise, OSAMCEP, full protocol (paper values read from Fig. 6):

| Quantity | Ours, 60 runs | Ours, 59 runs (post hoc) | Paper, 60 runs | Limit | Check |
| --- | --- | --- | --- | --- | --- |
| Final surface coverage | 0.976 | 0.992 | 0.996 | 0.946 or more | pass |
| Final entropy (Sh) | 172.6 | 155.3 | 142.5 | 114.0 to 171.0 | **fail** |
| First view with 80 % coverage | 5 | 5 | 5 | 3 to 7 | pass |

The checks apply to the 60 runs. The 59 runs leave out plant 7 from pose 0.

```
[demo] OSAMCEP, clean segmentation, mean of 60 runs (paper: 60 runs)
[demo]   view                    0       5      10      15      20      29
[demo]   coverage ours       0.156   0.825   0.942   0.964   0.971   0.976
[demo]   coverage paper      0.179   0.845   0.962   0.987   0.993   0.996
[demo]   entropy  ours       679.1   368.3   301.8   248.1   212.1   172.6
[demo]   entropy  paper      655.1   341.8   278.7   225.7   184.0   142.5
[demo]   first view with 80 % mean coverage: ours 5, paper 5
[demo]   checks (coverage, entropy, views to 80 %): [True, False, True]
[demo] RESULT: FAIL
```

With noise:

| Metric | Final coverage, 24 runs | Paper | View with 80 %, 24 runs | Poses 3, 6, 9 only (post hoc) | Paper |
| --- | --- | --- | --- | --- | --- |
| OSAMCEP | 0.752 | 0.953 | never | 9 | 11 |
| RS | 0.935 | 0.926 | 13 | 11 | 12 |
| MI | 0.901 | 0.913 | 18 | 17 | 18 |

The secondary criterion fails too. Five OSAMCEP runs ended at zero coverage: pose 0 of plants 4 to 8.
These are the first runs after each change of plant. OSAMCEP is first in the list of metrics, so RS
and MI never run in that position. The comparison is therefore only fair on the other start poses,
where the paper's order holds: OSAMCEP, then RS, then MI. On those poses RS ends with about the same
coverage as OSAMCEP (0.955 and 0.951).

Default demo (six plants, start pose 0), two runs:

| Run | Final coverage | Final entropy (Sh) | View with 80 % | Verdict |
| --- | --- | --- | --- | --- |
| 1 | 0.834 | 325.1 | 10 | FAIL |
| 2 | 0.834 | 325.1 | 10 | FAIL |

It fails because start pose 0 always follows a change of plant, the case in which the defect appears.
In the full protocol, each of the other nine start poses meets all three limits when averaged over the
six plants.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jrcuaranv__nbv_planning.git
cd jrcuaranv__nbv_planning
docker build -t osrr/jrcuaranv__nbv_planning:demo .
# default demo, about 9 minutes; prints FAIL, see Result
docker run --rm osrr/jrcuaranv__nbv_planning:demo
# full protocol, about 80 minutes
mkdir -p results && chmod a+w results
docker run --rm -e POSES=0,1,2,3,4,5,6,7,8,9 -e MAX_MINUTES=240 -e OUT_DIR=/results \
  -v "$PWD/results:/results" osrr/jrcuaranv__nbv_planning:demo
# noisy comparison, about 95 minutes (use an empty results folder)
docker run --rm -e POSES=0,3,6,9 -e METHODS=OSAMCEP,RS,MI -e NOISE=true -e MAX_MINUTES=240 \
  -e OUT_DIR=/results -v "$PWD/results:/results" osrr/jrcuaranv__nbv_planning:demo
# the defect: the same plant and pose, stuck and not stuck
docker run --rm -e PLANTS=7 -e POSES=0 osrr/jrcuaranv__nbv_planning:demo
docker run --rm -e PLANTS=7 -e POSES=1,0 osrr/jrcuaranv__nbv_planning:demo
```

## Limitations / notes

- Only Fig. 6 can be reproduced from the released code. UVC, UVPC, OAE and AE are available through
  `METHODS` but were not run; RS and MI were run only with noise.
- The noisy comparison has 24 runs per metric (paper: 60); the pose-matched one has 18.
- Clearing `sem_centroids` alone would not repair the planner: with an empty list, the loop in
  `nbv_planner()` neither moves the camera nor counts a view, so it would not end. It would also need
  a fallback view.
- Without the stuck run, the final entropy is still 9 % above the paper's. The cause is not known. Did
  the paper's runs use the same start poses or parameters as the released code? Not confirmed.
- Equation 4 and the code use the natural logarithm, while the paper gives the unit as Sh (base 2).
  Both sides are compared as published.
- Runs repeat closely: plant 3 from pose 0 gave 0.995 and 88.5 Sh in two separate runs.

## Reviewer note (2026-12-22)

- Recomputed from the per-run coverage and entropy files, at 30 views: 60 runs without noise (0.976, 172.6 Sh, view 5), 59 without the stuck run (0.992, 155.3 Sh), and the noisy comparison (OSAMCEP 0.752 / never, RS 0.935 / 13, MI 0.901 / 18; start poses 3, 6 and 9: 9, 11 and 17). The stuck runs are plant 7 pose 0, and pose 0 of plants 4 to 8 with noise.
- The cause is confirmed in the source: `sem_centroids` is set in `__init__` and replaced in `callback_semantic_centroids` only when new clusters arrive; `run_mapping_multiple_plants` resets the other state between runs but not this list.
- The result stays `partial`: the entropy misses the pre-set limit by 1.6 Sh and the noisy ranking fails. The analyses without the stuck runs are post hoc.

## Added while preparing the pull request (2026-12-22)

- Fig. 6 was read again from the vector curves of the PDF: same values as `docker/paper_fig6.csv` for OSAMCEP,
  RS and MI. With noise the curves reach 80 % at views 11, 12 and 18, counting the start view as 0. The text of
  the paper says 10 viewpoints, and 11 to 17 for the other metrics.
- Why the first view can give no cluster. Without noise, the first view of plant 7 leaves only three fruit voxels
  in the map, too scattered for the clustering (DBSCAN in `SemanticOcTree.hxx`, 0.05 m, at least 3 points). With
  noise, the planner calls `np.random.seed(0)` before the start poses of each metric. The two numbers drawn for
  the first image are then always 0.549 and 0.715, and the second one labels the fruits as leaves. So the first
  noisy image of start pose 0 never shows a fruit, and the first metric after each change of plant gets stuck.
- Possible fix, tested outside this image on a modified copy of `nbv_planner.py`: empty `sem_centroids` before
  each run and, while there is no cluster, move to the next start pose and count it as a view. One run each,
  final coverage at start pose 0: plant 7 without noise 0.982 (0.019 before); plants 4 to 8 with noise 0.988,
  0.994, 0.927, 0.979 and 0.922 (0 before). The full protocol was not repeated with this change.
