# Experiments

Runs and evaluations with numbers, oldest first. Template for a new entry (skill
`kb-update`): Date, Commit, Command, Seeds, Result, Conclusion, links. Raw outputs stay in
`runs/` (git-ignored); curated figures go in `docs/images`.

## Seed registry

Orchard ids are `<size> #<seed>`. Used so far (development or held out): small 0-8,
medium 0-7, large 0-3. Fresh held-out orchards must use new seeds: small 9 and up,
medium 8 and up, large 4 and up. Update this list after every round. See
[[freeze-before-held-out-runs]].

## Depth evaluation

- Script: `eval_depth.py`, 16 frames of a medium orchard ([[script:eval_depth]]).
- Raw network: scale about 5x off at drone height (AbsRel about 3.9). After
  [[ground-plane-scale]]: AbsRel 0.09 at 0-2 m, 0.12 at 2-5 m, 0.14 at 5-10 m, 0.3-0.5 beyond
  10 m.
- Conclusion: map trunks only within 5 m and free space within 8 m ([[trunk-detection]],
  [[occupancy-grid]]).

## VO on a scripted flight

- Script: `eval_vo.py --size medium --seed 2 --alleys 3` ([[script:eval_vo]]), 171 m, no
  map-based correction.
- Network depth: ATE 0.58 m, final error 0.30 m, heading error 1.7 deg. Simulator depth: 0.10 m
  / 0.18 m / 0.1 deg. See [[visual-odometry]].

## Held-out round 1

- Commit 5e0b4a2, frozen. Orchards: small 3 and 4, medium 2 and 3, large 1 (camera only and
  perfect sensing).
- Two failures, fixed in 06541c7: [[held-out-round-1-failures]]. These orchards then became
  development orchards.

## Held-out round 2

- Commit 06541c7, frozen. Fresh orchards: small 5 and 6, medium 4 and 5, large 2.
- Camera only: rows 6/6, 5/5, 11/11, 11/11, 18/19 (large #2 width -12.1 %); 0 collisions.
  Perfect sensing: 5 of 5 exact, sizes within 2 %.

## Held-out round 3

- Code 4bc91dc (06541c7 plus the stall watchdog), run unchanged. Fresh orchards: small 7 and 8,
  medium 6 and 7, large 3.
- Camera only: 3 of 5 exact (medium #7 13/12 from short spacing, large #3 22/19 from drift
  after 1 km). Perfect sensing: 5 of 5. See [[short-row-spacing-in-wide-alleys]] and
  [[edge-drift-on-long-flights]].

## Final totals

- Frozen code on all 21 orchards (11 development, 10 held out), camera only: rows exact 15 of
  21 (held out 7 of 10), never off by more than 3; median error 2.6 % length, 6.6 % width;
  99-100 % coverage; 10.5 km flown; one run touched a tree (10 s). Perfect depth + pose: 21 of
  21 exact.
- Write-up: `docs/OrchardScout_writeup.pdf`; video `docs/media/orchardscout_demo.mp4`
  ([[script:make_video]], [[script:build_writeup]]).

## Explorer-v2 comparison

- Branch `explorer-v2`: along-row frontier relevance 8 m, safe exit from inflated obstacles,
  back-out escape when stuck twice, every tree contact logged. Run unchanged on all 21
  orchards; round 3 was its held-out set.
- Camera only: 15 of 21 exact (same as frozen code); round 3: 4 of 5; large: 4 of 4 (frozen 1
  of 4); small and medium: 11 of 17 (frozen 14 of 17); median length / width error 5.2 % /
  4.6 %. Perfect sensing: 21 of 21 with 100 % coverage. No early stops, livelocks or contacts in
  42 runs.
- Conclusion: exploration failures are gone; camera-only row counting is limited by drift and
  depth, not by the explorer. Development continues from this branch. See [[explore]] and
  [[frozen-code-is-the-reported-reference]].

## Home PC benchmark

- Date: 2026-11-26. Commit 4848b17. RTX 2060 SUPER 8 GB, torch 2.7.1+cu128.
- `check_env.py`: MuJoCo offscreen render 39.7 ms per 640x480 frame. Tests: 35 of 35 pass.
- Depth network ([[depth]]), 640x480 frame, input 518: fp32 56-60 ms (GTX 1650: 136 ms), fp16
  26 ms. Median relative difference fp16 vs fp32: 0.04 %, but measured on a random-noise image
  only.
- Conclusion: fp16 is 2.1x faster here. Before switching, check on rendered orchard frames that
  depth, VO and mapping results do not change ([[fp32-depth-on-gtx-1650]]).

## Trunk perception evaluation

- Date: 2026-11-26. Commit: b23da56 (refined-window fix included). Script:
  `eval_trunks.py --world realistic --size small --seed 1 --alleys 2` ([[script:eval_trunks]]),
  true camera pose, every 3rd frame, about 300 matched detections; also `--depth gt` on seed 0.
- Position (network depth): median error 0.17 m, p90 0.40 m; across the viewing ray 3 mm
  median at every range, along it +0.03 m (2-3 m), +0.12 m (3-4 m), +0.18 m (4-5 m) median
  bias. Image-refined centres: 0.18 m, no better.
- Diameter: median |error| 5.4 % (network), 1.9 % (perfect depth); single-detection class
  right 92.7 % (network), 97.8 % (perfect depth); 2-3 m 100 %, 4-5 m 89 %.
- fp16 vs fp32 depth: same numbers (0.172 vs 0.169 m; 92.7 vs 92.8 %); GPU 56 C vs 68 C
  with 11 thermal pauses.
- Conclusion: position error is range, so fuse views in information form
  ([[information-form-trunk-fusion]]); use the image for diameter only
  ([[diameter-only-from-the-image-refinement]]); fp16 by default.

## Sky mask evaluation

- Date: 2026-11-26. 25 frames per world (small #2), against rendered depth beyond 400 m.
- Missed sky: classic 0.7 %, realistic clear 0.4 %, realistic overcast 0.5 % (colour rule
  alone: 100 %). Wrongly called sky: 1.4-1.9 % of the sky area, median true depth 130-150 m,
  under 1 % of them within 10 m. See [[overcast-sky-mask]].

## Realistic world smoke run

- Date: 2026-11-26. Commit: 60ba0d4 minus the perfect-pose height fix. Realistic small #0,
  alley start, perfect depth and pose, wind 2.3 m/s, terrain relief 1.5 m.
- Explored, 6 / 6 rows, length +0.04 %, width -0.8 %, 0 contacts, 100 % coverage, 133 m.
  Tree classes: 51 of 95 trees classified, all 51 correct; 39 mapped trees unclassified.
  Hazards: 91 % of the obstacles passed within 3 m detected, but only 18 % of hazard cells
  on obstacles ([[perfect-pose-on-uneven-ground]], fixed).
- Timing: mapping 86 ms per frame, 80 ms of it the hazard grid; rewritten with a local
  window: 36 ms.

## Realism v1

- Date: 2026-11-26. Commit: 60ba0d4 (thermal guard tightened in cb523d0 during the batch, no
  agent change). Development runs. Command and log: `runs/realism_v1/COMMANDS.txt`.
- Realistic world, camera only: small #0 6/6 rows (length -0.1 %, width -3.2 %); small #1
  6/5 (row spacing -35 %, 112 trunks mapped for 62 trees); small #2 6/6 but length +29 %,
  width -17.5 %; medium #0 12/12 (length +7.7 %) with 19 contact events (16 with three low
  branches, one lasting 2 s; 3 with a trunk). Perfect sensing: small #0, #1 rows exact, small
  #1 length +10.5 %, one 0.1 s bush graze.
- Classic world, camera only, regression check against the frozen README rows: small #0 6/6
  (+9.9 % / -4.4 %; frozen +7.4 / -0.1), #1 6/5 (width +20 %, spacing -3.7 %: an extra edge
  row; frozen 5/5), #2 6/6 (+2.9 / -5.4; frozen +2.6 / -8.4).
- Tree classes 88-100 % right where classified, 50-60 % of mapped trees classified.
- Conclusion: two failures found and fixed in 02841d0 ([[bushes-mapped-as-trunks]],
  [[hillside-in-the-hazard-band]]); branch contacts remain open ([[low-branch-contacts]]).

## Branch approach test

- Date: 2026-11-27. Scratch script (true pose, no wind): approach 21 low branches (tips at
  0.85-1.3 m) of realistic small #0-#5 head-on from 4 m and record when hazard cells appear on
  the outer half of the branch.
- Perfect depth: 21 / 21 marked, all on the first frame at 4 m (pixel stride 4 or 2).
- Network depth: 12 / 21 at stride 4, 14 / 21 at stride 2; median first detection 3.4 m.
- Conclusion: the limit is monocular depth on small leaf clusters and thin branches against
  the canopy, not the hazard grid's sampling.

## Realism v2

- Date: 2026-11-27. Commit: 5ef9ca4 (bush rejection, hazard ground surface, info fusion).
  Development runs, `runs/realism_v2/COMMANDS.txt`; at most two camera runs at once with the
  GPU watchdog (peak 67 C).
- Realistic, camera only: small #0 6/6 (+7.6 % / -2.2 %), small #0 overcast 6/6 (+2.0 /
  -3.2, two 0.1 s contacts), small #1 5/5 (+8.6 / -0.5), small #2 6/6 (+1.6 / -3.1), medium
  #0 12/12 (+2.7 / -1.1) with 13 contact events (11 branches). Size classes 77-98 % right,
  60-75 % of mapped trees classified. Obstacles seen within 4 m that were marked: 14-59 %.
- Realistic, perfect sensing: small #0-#2 rows exact, sizes within 2.2 %, obstacles marked
  100 %, 72-93 % of hazard cells on real obstacles; medium #0 stopped "unreachable" at 68 %
  ([[perfect-pose-on-uneven-ground]], a test-harness fault, fixed in a7d2706).
- Classic small #0-#2 with `--fusion mean`: 6/6, 5/5, 6/6 (info, realism_v1: 6/6, 6/5, 6/6).
- Conclusion: the bush fix works (small #1 6/5 -> 5/5, small #2 length +29 % -> +1.6 %);
  hazard detection from network depth and low branch contacts remain the weak points
  ([[low-branch-contacts]]).

## Realism v3

- Date: 2026-11-27. Commits a7d2706 (level perfect pose, fusion mean), e0a6918 (near-tree
  cost), 1c7855f (bump detection). `runs/realism_v3/COMMANDS.txt`.
- Realistic medium #0 perfect sensing, level pose: explored, 12/12, length +0.1 %, width
  +0.2 %, 100 % coverage, no contact; 91 % of hazard cells on real obstacles, 95 % of the
  obstacles seen within 4 m marked; size classes 100 % (291 of 342 trees classified).
- Realistic medium #0 camera only, baseline (a7d2706): 12/12, +5.5 % / +2.3 %, 15 contact
  events (8 branch, 7 bush). Diagnostics: the long ones were the drone pressing on at 1 m/s
  commanded into a bush (10 s) and a branch (22 s), dead ahead and in view for 5-25 s, with
  the nearest hazard cell 0.55 m (bush) and 1.1-2.0 m (branch) away: detected but placed too
  far, so the 0.38 m safety stop never fired.
- Same with `--near-tree-cost 3`: 10/12 rows (width -21 %), 21 contact events (20 branch).
  One run each, but no sign that keeping to the alley centre helps; it stays off.
- Bump detection (1c7855f), camera only: medium #0 12/12 (+5.1 % / -3.0 %), 9 bumps, 18
  contact events totalling 2.6 s, longest 0.5 s (baseline: 15 events, 29.8 s, longest 19.6
  s); small #2 6/6 (+8.1 % / -7.5 %), no bump, no contact.
- Conclusion: bump detection turns long pushes into brief touches; it does not prevent the
  first touch. Kept on by default.

## 3-D map evaluation

- Date: 2026-11-27. Commits f776187 (perfect sensing), db66609 (network). Command:
  `eval_3d.py --size small --seed 2 --alleys 2 [--depth gt] [--pose gt]`
  ([[script:eval_3d]], scores [[3-d-map-scores]]). Farm small #2, scripted route along two
  alleys sidestepping clutter (574 frames, no contact), sunny, 10 cm voxels, 7 m range.
- Perfect depth and pose: precision 0.92, recall 0.82, F 0.86 at 0.2 m (F 0.64 at 0.1 m,
  0.93 at 0.3 m). Per class (P / R): ground 0.89 / 0.80, trunk 0.94 / 0.96, branch
  0.96 / 0.58, foliage 0.99 / 0.89, undergrowth 0.98 / 0.77, structure 0.86 / 0.43.
- Network depth (DA2 Small), perfect pose: 0.77 / 0.75 / F 0.76 (F 0.53 at 0.1 m, 0.83 at
  0.3 m), 209 k voxels. Trunk 0.39 / 0.49, branch 0.71 / 0.58, foliage 0.59 / 0.65,
  undergrowth 0.51 / 0.66, ground 0.92 / 0.84.
- Camera only (network depth, visual odometry): 0.77 / 0.73 / F 0.75 (0.83 at 0.3 m); pose
  error median 0.59 m, max 1.09 m. The surface scores barely move with the pose error,
  because the error runs mostly along the rows, where repeated trees and flat ground hide a
  shift: a limitation of surface-distance scores in an orchard.
- Timing per frame: depth 37 ms (fp16), odometry 44 ms, 2-D maps 66 ms, voxels 26 ms.
- Conclusion: the 3-D map is limited by monocular depth, worst on trunks (smeared into the
  background at their edges) and thin branches. Next: tune range and evidence settings on a
  dump ([[script:sweep_voxels]]), trunk columns from the trunk map, a larger depth model.

## Depth Anything 3 check

- Date: 2026-11-27. 6-12 farm frames (small #3), sunny. DA2 Small: 31 ms, after the
  ground-plane scale median relative error 4.3 %. DA3 Metric Large (fp16, input 504):
  90 ms, 2.2 GB; raw output within 20 % of metric (gt / pred 0.79-0.83), 6.7 % error with a
  perfect per-image scale, but the ground-plane scale fails (1.39 instead of 0.80: its
  nearest ground is tilted ~13 deg). See [[depth-anything-3-not-adopted-for-now]].

