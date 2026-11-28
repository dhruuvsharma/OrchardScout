# Status

Loaded into every session through CLAUDE.md. Keep it under ~50 lines; details go in the other
notes. Update it whenever the plan changes (skill `kb-update`).

## Now

- Commit 4848b17 is the frozen reference code for the classic-world README results
  ([[final-totals]], [[frozen-code-is-the-reported-reference]]). `main` (pushed) =
  explorer-v2 + realism work ([[realistic-world]], [[hazard-grid]], [[bump-detection]],
  [[gpu-thermal-guard]]).
- Branch `world3d` (not pushed): [[farm-world]], [[voxel-map]] (3-D world of cubes,
  viewer / GLB / PLY), [[image-filters]], [[drone-link]] (sim drone and ground station over
  UDP, H.264, Wi-Fi emulation, Tello and video sources, calibration). README section
  "3-D map, image filters and the drone link". Results: [[3-d-map-evaluation]] (F at 0.2 m:
  perfect 0.86, DA2 Small 0.76, DA2 Large 0.81), [[filter-evaluation]],
  [[networked-flights-v1]], [[networked-flights-v2]], [[farm-world-trunks-and-odometry]].
- `main` = `world3d` (pushed 2026-11-27, fd058b7 and later). Update video:
  `docs/media/orchardscout_update.mp4` ([[flight-recorder-and-dashboard-video]]).
- To re-run: medium #0 over Wi-Fi (stopped by a harness bug, fixed:
  [[lockstep-timeout-during-thermal-suspension]]) and small #2 with DA2 Large (stopped by
  hand). DA2 Large small #0 flight failed (pose error 7.6 m): cause open.

## Open problems (in order)

1. Farm world: odometry drift (~3 % of distance) and trellis posts mapped as trees make row
   lengths 16-28 % long ([[posts-mapped-as-trees]], [[ruts-bias-the-ground-plane-scale]]).
2. Wires (trellis, fences) are invisible ([[wires-are-invisible-to-the-camera]]); obstacles
   from monocular depth in general ([[low-branch-contacts]]).
3. Real time: ~0.2 s per frame on this PC; DA2 Large (best 3-D map) 0.12 s for depth alone.
4. Labels: trunk 0.45, branch 0.17 IoU from rules; a learned segmentation (e.g. distilled
   from SAM 3 on real footage) is the next step.

## Next steps

- Real phone video through `ground_station.py --link video --calib` ([[real-video-test]]),
  then a Tello ([[hardware-plan]]); loop closure against [[edge-drift-on-long-flights]].

## GPU rules on this PC

- At most two camera runs at once (a networked flight counts as one). Keep
  `tools/gpu_watchdog.py --match scripts --pause-at 62 --resume-at 56` running during
  batches; stop it only via the stop file (`runs/gpu_watchdog.stop`). Not with real-time
  runs (a suspended drone looks like a lost link). At 65 C the reading overshot to 71 C
  twice; the user's limit is 70 C.

## Real video test

- Phone 1x lens, landscape 1080p30, stabilisation off, focus/exposure locked, about 1 m high,
  tilted so the bottom tenth is ground; walk an alley and return to a marked start (loop gap
  = drift); pace a few tree spacings; film a checkerboard ~20 s for calibration
  (`calibrate_camera.py`), then `ground_station.py --link video --video ... --calib ...
  --no-explore`. Risks: [[expected-on-real-footage]].

## Hardware plan

- A drone under 250 g first (Tello-type, or Crazyflie 2.1 + AI-deck); in Japan 100 g and up
  must be registered (a Tello is 80 g). `orchardscout/link/tello.py` is written to the SDK
  docs, untested; measure stick-to-velocity gains and latency first.
