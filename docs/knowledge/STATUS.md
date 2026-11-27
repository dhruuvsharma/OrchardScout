# Status

Loaded into every session through CLAUDE.md. Keep it under ~50 lines; details go in the other
notes. Update it whenever the plan changes (skill `kb-update`).

## Now

- `main` (4848b17) holds the frozen reference code and the README results (classic world).
  See [[final-totals]] and [[frozen-code-is-the-reported-reference]].
- Branch `realism` (main + explorer-v2 + realism work) is the development line, not pushed:
  realistic world ([[realistic-world]]), tree size classes ([[tree-size-classes]]), hazard
  grid ([[hazard-grid]]), bump detection ([[bump-detection]]), overcast sky mask, GPU thermal
  guard + `tools/gpu_watchdog.py` ([[gpu-thermal-guard]]), fp16 depth default. README has a
  "Realistic world (development)" section with the results.
- Realistic world, camera only: rows exact in 8 of 9 runs (small #0-#2, small #0 overcast,
  medium #0; the miss was the near-tree-cost variant); perfect sensing rows exact on small
  #0-#2 and medium #0 ([[realism-v2]], [[realism-v3]]).

## Open problems (in order)

1. Obstacles from monocular depth: only 7-59 % of bushes and branches seen within 4 m get
   marked (perfect depth 95-100 %); brief branch touches remain even with bump detection
   ([[low-branch-contacts]]). Next: looming / time-to-contact from optical flow, a learned
   obstacle segmentation, or plan a forward rangefinder for the real drone.
2. Only 60-75 % of mapped trees get a size class (two close diameter measurements needed).
3. Evaluate on more realistic orchards (medium #1-#7, a large one) before any held-out round;
   fresh realistic held-out seeds follow the registry (small 9+, medium 8+, large 4+).
4. Decide whether to commit `docs/knowledge`, `tools/kb.py` and CLAUDE.md (still untracked;
   the repo is public) and whether to merge `realism` into `main` or keep it a branch.

## Next steps (unchanged)

- Real phone video test ([[real-video-test]]); loop closure against
  [[edge-drift-on-long-flights]]; short spacing in wide alleys; a small drone ([[hardware-plan]]).

## GPU rules on this PC

- At most two camera runs at once. Keep `tools/gpu_watchdog.py --match run_explore
  --pause-at 65 --resume-at 58` running during batches; stop it only via the stop file
  (`runs/gpu_watchdog.stop`), never by killing it while runs are suspended.

## Real video test

- Phone 1x lens, landscape 1080p30, stabilisation off, focus/exposure locked, about 1 m high,
  tilted so the bottom tenth is ground; walk an alley and return to a marked start (loop gap
  = drift); pace a few tree spacings; film a checkerboard ~20 s for calibration. To build:
  `calibrate_camera.py`, `run_video.py`. Risks: [[expected-on-real-footage]].

## Hardware plan

- A drone under 250 g first (Tello-type, or Crazyflie 2.1 + AI-deck); in Japan 100 g and up
  must be registered. Needs a forward camera, known flight height, offboard compute at first.
