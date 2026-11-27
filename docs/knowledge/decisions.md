# Decisions

Design and process decisions, newest last. Template: Date, Decision, Why, Alternatives,
Revisit when. Mark replaced decisions "Superseded by [[...]]" instead of deleting them.

## MuJoCo instead of Isaac Sim

- Date: 2026-11 (project start). Decision: simulate with MuJoCo 3.x, rasterised rendering.
- Why: the development laptop had a GTX 1650 (4 GB); Isaac Sim needs an RTX GPU. The agent
  only receives RGB frames, so perception, mapping and exploration do not depend on the
  simulator ([[sim]], [[orchard]]).
- Revisit when: photorealism or PX4 software-in-the-loop is needed. The home PC's RTX 2060
  SUPER (8 GB) is below Isaac Sim's recommended spec.
- 2026-11-26: re-checked for the realism work. Isaac Sim 5.x asks for at least an RTX 3070
  (8 GB) and 32 GB RAM; this PC has an RTX 2060 SUPER and 16 GB, and C: is nearly full. Kept
  MuJoCo and built the realism into it ([[realistic-world]]); the agent still sees only RGB,
  so a later move to Isaac Sim would not change it.

## Known flight height as the scale prior

- Decision: the only prior is a known flight height (1.0 m), held by the flight controller as
  real multirotors do with a barometer or rangefinder. It fixes the metric scale of monocular
  depth ([[ground-plane-scale]]), like the known camera height in monocular odometry for cars.
- Rule: any new prior must be stated in the README.

## Narrow ground band

- Decision: fit the ground plane to the bottom 12 % of the image, not 28 %.
- Why: the network compresses depth with distance even on flat ground; the wide band biased
  depth 3-5 % short at 0-4 m and odometry scale by about 4 %; 12 % gives 0-2 %.
- Rejected: a joint fit of scale, depth compression and plane tilt (not identifiable).

## No ground snapping

- Decision: `ground_snap` stays off in [[perception]].
- Why: snapping ground pixels to the fitted plane ties every ground point's error to the
  per-frame plane tilt; it made heading drift worse.

## Obstacles only from trunk clusters

- Partly superseded by [[hazards-from-a-height-aware-grid]]: trunks are still the only
  obstacles from raw clusters, but bushes and branches now come from the hazard grid.


- Decision: raw depth points never mark obstacles; only [[trunk-detection]] does.
- Why: over open grass the network bends the ground upwards and the whole field became
  obstacles ([[rising-ground]]).

## Structure-based drift correction instead of loop closure

- Decision: correct drift with orchard structure ([[row-compass]], [[row-lattice]],
  [[landmark-re-sighting]]) rather than a pose graph.
- Why: cheap, local and robust to look-alike trees. Limit: fails once drift exceeds half a row
  spacing ([[edge-drift-on-long-flights]]).
- Revisit when: working on the large orchards; re-seen rows are the natural loop-closure
  constraint.

## fp32 depth on GTX 1650

- Superseded on the home PC by [[fp16-depth-on-the-rtx-2060-super]].
- Decision: run the depth network in fp32 (`depth.py`, `fp16=False`).
- Why: on the GTX 1650, fp16 was 3-4x slower (no tensor cores). fp32: 136 ms at input 518,
  71 ms at 392, 33 ms at 266.
- Revisit: on the RTX 2060 SUPER (Turing: fp16 tensor cores, no bf16) fp16 takes 26 ms and fp32
  56 ms per frame ([[home-pc-benchmark]]). Pending: confirm on orchard frames, then switch the
  default.

## Freeze before held-out runs

- Decision: commit and freeze the code, then run orchards never run before; report failures
  as they happened. When a held-out failure is fixed, those orchards become development
  orchards and a fresh round is needed. Seeds used so far: [[seed-registry]].
- Why: avoids tuning on the test set; the README's credibility rests on it.

## Frozen code is the reported reference

- Decision: README numbers are those of the frozen code (06541c7, plus the 4bc91dc watchdog);
  `main` 4848b17. `explorer-v2` was tried after the freeze and is reported separately.
  Development continues from `explorer-v2` ([[explorer-v2-comparison]]).
- Rule: do not change README numbers without re-running the protocol.

## fp16 depth on the RTX 2060 SUPER

- Date: 2026-11-26. Decision: `run_explore.py` runs depth in fp16 by default (`--precision`).
- Why: on orchard frames fp16 gives the same trunk errors, diameters and classes as fp32
  ([[trunk-perception-evaluation]]), at half the GPU time (26 vs 56 ms) and with the GPU at
  56 C instead of 68 C with thermal pauses ([[gpu-thermal-guard]]).
- Not yet checked: VO and size results over full runs in fp32 vs fp16 on the same orchards.
- `MonoDepth` itself still defaults to fp32 (other scripts, other GPUs).

## Realistic world from a separate random stream

- Date: 2026-11-26. Decision: realism is a second world (`--world realistic`), drawn from
  `default_rng([seed, 7177])` on top of the classic layout; flight and camera effects use
  `default_rng([seed, 31337])`. The classic world is unchanged.
- Why: the README numbers belong to the classic world and must stay reproducible; the same
  seed gives the same rows and trunk positions in both worlds, so results can be compared
  orchard by orchard.

## Tree classes by trunk diameter

- Date: 2026-11-26. Decision: small / medium / large are defined by trunk diameter (14 and
  24 cm bounds, [[trees]]), not by crown size or height.
- Why: trunk caliper is how trees are graded, the camera at 1 m sees every trunk at 1-4 m,
  and the image measures it to about 5 % ([[trunk-perception-evaluation]]). Crowns overlap
  and are only partly visible from under the canopy.
- This is a definition of the task, not a prior about any orchard.

## Diameter only from the image refinement

- Date: 2026-11-26. Decision: the mapper keeps the depth-cluster centre of each trunk and
  takes only the diameter from [[trunk_vision]].
- Why: the refined (image-edge) centre was no better than the cluster centre (median 0.177 vs
  0.172 m); across the viewing ray both are within 3-5 mm, the error is range. Position gains
  come from [[information-form-trunk-fusion]] instead.

## Hazards from a height-aware grid

- Date: 2026-11-26. Decision: bushes and branches come from a separate evidence grid
  ([[hazard-grid]]) limited to 0.55-1.45 m and 4 m, not from raw depth points in the
  occupancy grid.
- Why: raw points failed before ([[rising-ground]], [[obstacles-only-from-trunk-clusters]]);
  within 4 m and above 0.55 m rising ground is rare, and a height-aware clear step keeps
  branches that ground rays pass under.
- Revisit when: real footage shows false hazards from grass, shadows or sky.

## Range weighted mean trunk fusion by default

- Date: 2026-11-27. Decision: `TrunkConfig.fusion = "mean"` (the reference weighting);
  information form stays as `--fusion info`.
- Why: in closed-loop camera-only flights on classic small #0-#2, information form was not
  better: rows 6/6, 6/5, 6/6 vs 6/6, 5/5, 6/6 with mean; length, width and trunk precision
  better with mean on #0 and #1 and with info on #2. One run each, not repeatable: no
  evidence either way, so the reference stays. In unit tests information form triangulates
  through a range bias that averaging keeps ([[information-form-trunk-fusion]]).
- Revisit when: a larger A/B (5+ orchards, both worlds), or with a pose graph, where bearing
  information should matter more.
