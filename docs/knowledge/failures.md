# Failures

Known failure modes: where they were seen, the cause, and the status. Template: Seen in,
What happened, Cause, Status (open / fixed in <commit or branch>).

## Edge drift on long flights

- Seen in: large #1, #2 and #3 (round 3), camera only: 19/17 rows (width +10.7 %), 18/19
  (width -12.1 %), 22/19 (width +7.2 %).
- Cause: flights of 0.9-1.6 km; near the outer edges odometry drift grew past half a row
  spacing, so the [[row-lattice]] put part of an edge row on the next lattice line (extra
  rows), or the map shrank until two rows merged.
- Status: open. Needs loop closure or a pose graph from re-seen rows. `explorer-v2` happened to
  count all four large orchards exactly ([[explorer-v2-comparison]]).

## Short row spacing in wide alleys

- Seen in: small #3, medium #3, medium #7 (round 3), camera only: 7/6, 13/12, 13/12 rows; the
  same mistakes with `explorer-v2`.
- Cause: in alleys of 5 m and more the spacing comes out 7-11 % short; depth is already
  compressed at about 4 m, and a shorter spacing fits one more row into the same width
  ([[row-spacing-measurement]], [[ground-plane-scale]]).
- Status: open. Ideas: close-range depth only, a learned depth correction for trunks, or
  fine-tuning on orchard data.

## Early stop when trunks are out of range

- Seen in: small #1 with perfect sensing (stopped with 75 % seen, length -41 %).
- Cause: free space is mapped to 8 m but trunks only to 5 m; looking down the rows pushed the
  frontier more than 5 m from any mapped tree, so it stopped counting
  ([[frontier-exploration]]).
- Status: fixed on `explorer-v2` (along-row relevance 8 m).

## Livelock beside a trunk

- Seen in: large #0 camera only, first attempt: stuck after 585 m with 75 % seen.
- Cause: parked next to a trunk, every new plan began with the same short hop past it, which
  the safety layer refused ([[safety-layer-and-stall-watchdog]]).
- Status: the watchdog (4bc91dc) ends such runs as "stuck"; `explorer-v2` escapes instead.

## Undiagnosed tree contact

- Seen in: large #0 camera only, second attempt: 10 s in contact with a tree.
- Cause: unknown; only the number of contact steps was logged.
- Status: `explorer-v2` logs every contact with its time and duration; none in 42 runs.

## Held-out round 1 failures

- Stopped before the orchard was seen (small #3 in both modes; medium #3 with perfect sensing
  after 3 m): with rows 5-6 m apart, every frontier was soon more than 5 m from a mapped tree.
  Fix: frontiers near the start count until the spacing is measured.
- Extra rows in wide alleys (medium #3: 16/12; small #4: 7/6): a short single-frame spacing
  estimate was used early and the row lattice forced it onto the map. Fix: only close-range
  spacing, and the drone turns to collect it ([[row-spacing-measurement]]).
- Status: fixed in 06541c7.

## Expected on real footage

Not seen yet; risks for [[real-video-test]]:
- the colour sky rule fails on white or grey skies ([[sky-and-depth-edge-masks]]);
- phone video stabilisation changes the effective intrinsics per frame;
- rolling shutter and motion blur when turning; auto exposure changes;
- uneven ground breaks the flat-plane assumption of [[ground-plane-scale]];
- people, leaves and shadows moving in the frame break static-scene tracking in [[vo]].

## Shadow acne on the height field

- Seen in: first realistic previews (2026-11-26): striped moire on the ground, tufts and
  soil strips in onboard frames, inside a triangle of the orchard.
- Cause: MuJoCo centres a directional light's shadow map on the light's position. With the
  light straight above the orchard and a low random sun, the shadow map slid to one corner,
  at a grazing angle where the height field shadowed itself.
- Status: fixed in a2ab51a: with random lighting the light sits on the sun ray through the
  orchard centre (`RenderConfig.aim_shadows`); shadows cover the orchard without acne. The
  classic scene keeps its light.

## Perfect pose on uneven ground

- Seen in: the first realistic perfect-sensing run: 680 hazard cells, only 18 % on real
  obstacles.
- Cause: `--pose gt` gave absolute heights; on hills the ground rose into the hazard band.
  The agent's own odometry measures height from the local ground plane every frame.
- Status: fixed in 60ba0d4: the perfect pose subtracts the ground height under the drone.
- Second cause (realism_v2 medium #0 perfect sensing: stopped "unreachable" at 68 %
  coverage inside ~1300 false hazard cells): the perfect pose also kept the tilt of the
  agent's first frame (levelled on the ground plane under the start). Across a medium
  orchard on a hillside that became ~1 m of height error: trunks left the detection band
  (a replay found detections in 9 of 111 frames near one tree line) while the hazard grid
  marked them, and the ground filled the hazard band where the error had the other sign.
  Fixed in a7d2706: level perfect-pose frame (heading and position only). The camera-only
  agent is not affected: odometry re-levels on the local ground every frame.

## Overcast sky not masked

- Seen in: realistic overcast frames: the colour rule found 0 % of a grey sky and the network
  put parts of it within 5 m.
- Status: fixed in 68f9f53 ([[overcast-sky-mask]]).

## Bushes mapped as trunks

- Seen in: realism_v1 (60ba0d4), realistic small #1 camera only (6 / 5 rows, row spacing
  -35 %, 112 confirmed trunks for 62 trees), small #2 (length +29 %, width -17.5 %), small #1
  perfect sensing (length +10.5 %), "large" trees in an orchard without any.
- Cause: a bush 0.4-1 m wide and up to 1.2 m tall passes the trunk test (compact column in
  the 0.25-1.45 m band). Headland bushes lengthened rows; alley bushes made extra rows and
  short spacing; and points near these "trunks" were excluded from the hazard grid.
- Status: fixed in 02841d0 (branch realism-dev): clusters wider than 0.5 m or green on the
  axis (normalised excess green > 0.2) go to the hazard grid. eval_trunks, perfect depth:
  false trunk detections 23 -> 0, real trunk detections lost 2 of ~690.

## Hillside in the hazard band

- Seen in: realism_v1, realistic small #0 perfect sensing: hazard blobs over the open
  headland; 6 % of hazard cells on real obstacles.
- Cause: hazard height was measured from the plane under the drone; ground rising 0.55 m
  within 4 m entered the band, although the altitude hold climbs with it.
- Status: fixed in 02841d0: heights above a ground surface fitted per frame
  ([[hazard-grid]]). First attempt (lowest point within 1 m per cell) failed where weeds
  hide the ground under a canopy.

## Thermal margin with four runs

- Seen in: realism_v1: the in-process guard (pause at 68 C, reads every 0.5 s) read 69 C
  four times; the watchdog (67 C, 0.25 s) read 69 C once. Never 70 C.
- Cause: with three camera runs and one other on the GPU, the core temperature rises more
  than 2 C between reads; one step of work cannot be interrupted.
- Status: guard now throttles from 62 C and pauses at 66 C (cb523d0); `tools/gpu_watchdog.py`
  suspends all runs at 65 C (resumes at 58 C). With four runs the GPU then cycles between 58
  and 65 C and runs at about half speed. Run at most two camera runs at once, or cap board
  power (`nvidia-smi -pl 125`, administrator).

## Low branch contacts

- Seen in: realism_v1 realistic medium #0 camera only: 16 contact events with three low
  branches (one 2 s); realism_v2 small #0 overcast: one 0.1 s branch contact.
- Cause: network depth misses about 40 % of low branches and leaf clusters
  ([[branch-approach-test]]); perfect depth finds all. Contact diagnostics
  (`run_explore.py`, 24c9c24) record mode, nearest hazard cell, time in view and wind drift
  for the next occurrences.
- Diagnosis ([[realism-v3]]): the long contacts were the drone pressing on into an obstacle
  dead ahead that monocular depth placed 0.5-2 m too far, not unseen obstacles or wind.
- Status: open. Keeping to the alley centre did not help (one run). Bump detection
  (1c7855f): forward command without odometry motion -> hazard ahead, back off, replan.
  Medium #0: contact time 29.8 s -> 2.6 s, longest 19.6 s -> 0.5 s; brief touches remain. Further ideas: looming / time-to-contact from optical flow, a learned
  obstacle segmentation, a forward rangefinder on the real drone.

## Segmentation ids blended by multisampling

- Seen in: first farm-world segmentation render: ids beyond the number of geoms
  (IndexError in MuJoCo's renderer).
- Cause: the offscreen buffer uses 4x multisampling; edge pixels average the id colours.
- Status: fixed (d2937d8): `segmentation()` uses its own renderer created with
  `offsamples = 0`.

## Renderer freed on the wrong thread

- Seen in: the link loopback test: Windows access violation in `Renderer.__del__`.
- Cause: the simulated drone ran (and created its OpenGL context) in a worker thread; the
  renderer was garbage-collected on the main thread.
- Status: fixed in the test: `sim.close()` on the thread that rendered. The drone process
  renders on its main thread.

## Scripted route through obstacles

- Seen in: the first `eval_3d.py` runs in the farm world: the lawnmower route ran into an
  alley bush and the harness pushed against it for 1000+ steps.
- Cause: the route ignores clutter; smoothing then undid most of a 1 m sidestep.
- Status: fixed (f776187): the harness shifts route points around obstacles (layout
  clearance at flight height), spreads each shift before smoothing, and stops after 100
  steps without progress.

## Hugging Face downloads fail on this Wi-Fi

- Seen in: downloading Depth Anything models: "error decoding response body", SSL record
  errors, stalled files.
- Status: worked around: `tools/fetch_model.py` downloads in 32 MB HTTP ranges with
  retries and checks SHA-256; models go to `D:/Cache/models` and are loaded from there.

## Filters too slow at full resolution

- Seen in: the first networked smoke run: the labeller took ~250 ms per frame (normals
  107 ms, parallax depth 73 ms in float64).
- Status: fixed: half resolution, float32, explicit cross products: ~35 ms.

## Depth Anything 3 bends the near ground

- Seen in: DA3 Metric Large on farm frames: ground-plane scale 1.39 instead of 0.80.
- Cause: the network's nearest ground (bottom 12 % of the image) is tilted ~13 deg, so the
  fitted camera height is wrong. See [[depth-anything-3-not-adopted-for-now]].
- Status: open (DA3 not used).

## Lockstep deadlock after a lost key frame

- Seen in: [[networked-flights-v1]], both Wi-Fi flights: "no_video" after 2 frames.
- Cause: the first H.264 frame (the key frame) was lost; every later frame referenced it
  and could not be decoded, so the ground station never answered, and the drone in
  lockstep waited for an answer. Also: at 2.5 Mbit/s a frame is ~20 datagrams, so 1 %
  datagram loss loses ~20 % of frames.
- Status: fixed (691f7b7): the drone re-sends an unanswered frame after 1 s (up to 5 times),
  the receiver ignores duplicates, the ground station answers unusable frames with "hold"
  and asks for a key frame after a gap (the drone forces the next frame to an IDR frame),
  and the bit rate is 1.2 Mbit/s. Loopback test with 15 % datagram loss.

## Wires are invisible to the camera

- Seen in: [[networked-flights-v1]]: most contacts were with trellis and fence wires (3 mm).
- Cause: a 3 mm wire spans under a pixel at 1 m; monocular depth never sees it.
- Status: open. Mapped posts in a line imply wires between them (a prior the planner
  could use); a real drone needs to keep away from fences and trellis rows, or a sensor
  that sees wires.

## Posts mapped as trees

- Seen in: [[farm-world-trunks-and-odometry]]: all false trunk detections with perfect depth
  were trellis posts; posts 0.8 m beyond the last trees also lengthen the rows.
- Status: open. Candidate rule: a trunk has foliage or branches above its canopy base, a
  post has none (the 3-D map has that information) and is perfectly uniform.

## Ruts bias the ground plane scale

- Seen in: [[farm-world-trunks-and-odometry]]: ~3 % depth stretch with perfect depth.
- Cause: the altitude hold keeps 1 m over the ground straight below (often a 2-6 cm rut in
  an alley), while the scale assumes 1 m over the plane fitted to the ground ahead. A real
  rangefinder over grass, ruts or berms does the same.
- Status: open. Possible fix: average the rangefinder against the fitted plane over many
  frames instead of trusting the nominal height frame by frame.


## Lockstep timeout during thermal suspension

- Seen in: [[networked-flights-v2]], medium #0 over Wi-Fi: "ground_timeout" after 86 frames.
- What happened: the GPU watchdog suspended both processes of the flight at 66 C. A run
  that started during the pause was not suspended (the watchdog only suspended the runs it
  found at the moment of crossing), kept the GPU at 61-67 C, so the resume point (58 C) was
  not reached for 7 minutes. On resume the drone counted those minutes as time waited for
  one command (limit 300 s) and stopped the flight.
- Cause: a harness bug, not the link: suspension time counted as waiting, and new runs
  escaped the pause.
- Status: fixed in fd058b7: the drone ignores time it was frozen (a gap of more than 5 s in
  its wait loop), and the watchdog also suspends runs that appear during a pause.

## Depth Anything V2 Small flat on real forest footage

- Seen in: [[fpv-forest-video-test]], the first run (DA2 Small, as in the simulator).
- What happened: the metric depth was almost constant over each frame (2.8-5.4 m raw, after
  the ground-plane scale 0.8-1.0 m for trunks, ground and distant forest alike). Odometry
  then integrated 14 m in 16.5 s, the heading swung by 180 degrees, and only 3 trees were
  mapped.
- Cause: the small metric outdoor model (fine-tuned on driving scenes) does not generalise to
  a blurred, close forest view in portrait format; DA2 Large on the same frames shows trunks,
  the ground slope and the far forest, DA3 Metric Large something in between (far-to-near
  depth ratio, 98th / 2nd percentile, on three levelled frames: DA2 Small 1.5-4.2, DA3 1.7-8.5,
  DA2 Large 3.4-20).
- Status: open for the small model. Real footage uses `--model da2-large` (0.35 s per frame
  at 360 x 640 on this PC, thermally paced).
