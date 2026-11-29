# Status

Loaded into every session through CLAUDE.md. Keep it under ~50 lines; details go in the other
notes. Update it whenever the plan changes (skill `kb-update`).

## Now

- Commit 4848b17 is the frozen reference code for the classic-world README results
  ([[final-totals]], [[frozen-code-is-the-reported-reference]]). `main` (pushed) =
  explorer-v2 + realism work ([[realistic-world]], [[hazard-grid]], [[bump-detection]],
  [[gpu-thermal-guard]]).
- `main` = `world3d` (pushed 2026-11-27 up to 937a1c7): [[farm-world]], [[voxel-map]],
  [[image-filters]], [[drone-link]]; results [[3-d-map-evaluation]], [[filter-evaluation]],
  [[networked-flights-v2]]; update video `docs/media/orchardscout_update.mp4`
  ([[flight-recorder-and-dashboard-video]]).
- Pushed 2026-11-29 (`main` = `world3d`, 6d8090b and later): roll levelling for banking video
  ([[attitude-from-trunk-lines]]), tested on a downloaded FPV forest clip
  ([[fpv-forest-video-test]]): roll found in 93 % of frames, 39 trees, but the scale rests
  on an assumed height, and DA2 Small fails on real footage (use DA2 Large). Its video is in
  `runs/fpv_test` only: the clip is someone else's, do not commit it.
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
5. Real footage: metric scale without a known height; DA2 Small fails, DA2 Large costs
   0.36 s per frame ([[fpv-forest-video-test]]).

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
  --no-explore --model da2-large` (`--level roll` if the camera banks). Risks:
  [[expected-on-real-footage]].

## Hardware plan

- A drone under 250 g first (Tello-type, or Crazyflie 2.1 + AI-deck); in Japan 100 g and up
  must be registered (a Tello is 80 g). `orchardscout/link/tello.py` is written to the SDK
  docs, untested; measure stick-to-velocity gains and latency first.
