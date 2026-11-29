# OrchardScout

**Camera-only drone exploration of an orchard whose size is unknown.**
A small multirotor flies under the canopy of a procedurally generated orchard with a single
RGB camera. From the camera alone it estimates depth, tracks its own motion, maps the trees,
explores until it has seen the orchard's edges on every side (then stops by itself), and
reports how big the orchard is: number of rows, row length, row spacing and overall extent.

**Results (final code, camera only, fully autonomous).** On 10 held-out orchards, in two
rounds of five that were never run before the code was frozen, the drone counted the rows
exactly in 7; it was one row off on two and three rows off on one (a 19-row orchard,
after 1.4 km of flight). Over all 21 orchards, including the 11 used during development:
rows exact in 15 of 21 and never off by more than 3; median error 2.6 % in row length and
6.6 % in orchard width; 99-100 % of every orchard observed; 10.5 km flown and one run
touched a tree (10 s of contact). With perfect depth and pose in place of the camera
pipeline, the same explorer counted the rows exactly in all 21. A revised explorer, tested
afterwards, matched these row counts with no exploration failure at all. Every run, and
every failure with its cause, is below.

![Exploring a medium orchard: onboard camera, monocular depth and the agent's live map](docs/images/demo.gif)

*Left: onboard camera (the only input) and the network's metric depth. Right: the agent's
own map: mapped trunks (red), flown path (blue), current plan (green), frontiers (cyan)
and the size estimate (magenta box). 20x real time. Full video (2 min, three orchards): [`docs/media/orchardscout_demo.mp4`](docs/media/orchardscout_demo.mp4).
One-page write-up: [`docs/OrchardScout_writeup.pdf`](docs/OrchardScout_writeup.pdf).*

## The task

| Requirement | How it is handled |
|---|---|
| Simulated orchard, different every run | Procedural generator: rows, row length, spacings, tree sizes, missing trees and position jitter are random per episode |
| Camera only at run time | One forward RGB camera (640x480, ~90 deg horizontal FOV). No LiDAR, depth sensor, GPS, IMU or ground-truth pose |
| Monocular depth | Depth Anything V2 (metric, outdoor, Small), rescaled online from the ground plane |
| Visual odometry | KLT tracking + PnP on metric depth, keyframes, ground-plane attitude/height constraint |
| Explores and builds a map | Occupancy grid + trunk landmark map; frontier exploration with a safety layer |
| Orchard size unknown | Only frontiers near mapped trees count, so exploration stops once the orchard and its edges have been seen; rows, spacing and extent are then read off the map |

Simulator ground truth (depth, pose, layout) is used **only to score runs**, never as an
input to the agent. **One stated prior:** the drone flies at a known height (1.0 m) held
by its flight controller, as real multirotors do with a barometer or range sensor; the
agent uses it to fix the metric scale of monocular depth, the way monocular visual
odometry on cars uses the known camera height above the road.

## Results

Each run is a fresh orchard, a random start (inside an alley or outside an edge, any
heading), and fully autonomous flight until the explorer decides the orchard has been
seen. *Camera only* is the real system. *Perfect depth + pose* replaces the network's depth
and the odometry with simulator ground truth, as an upper bound for the exploration and
size-estimation logic.

**Evaluation protocol.** The code was frozen and run on five orchards it had never seen
(held-out round 1, at the end of this section). That round exposed two failures, so they
were fixed and those five orchards became development orchards. The fixed code (commit
`06541c7`) was frozen again and run on five *new* orchards (round 2). Five more new
orchards (round 3) were generated later to test a revised explorer (end of this section);
the final code was run on them unchanged, so they are a second held-out round for it. Every
number below comes from that final code (the round-3 runs and one other used `4bc91dc`,
which only adds a stall watchdog; see the failure cases), and round 1 is reported as it
happened.

**Held-out orchards, round 2** (never run before the final code was frozen):

| orchard (true size) | start | sensing | rows est / true | length err | width err | row spacing err | flown (m) | coverage | collisions | VO drift | trunk P / R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small #5: 6 rows, 32 x 23 m | alley | camera only | 6 / 6 | +9.4 % | -4.1 % | -4.1 % | 158 | 100 % | 0 | 1.8 % | 0.28 / 0.44 |
| small #6: 5 rows, 24 x 16 m | edge | camera only | 5 / 5 | +1.4 % | -5.8 % | -5.8 % | 92 | 100 % | 0 | 2.3 % | 0.39 / 0.49 |
| medium #4: 11 rows, 55 x 59 m | alley | camera only | 11 / 11 | +2.1 % | -9.4 % | -9.4 % | 695 | 100 % | 0 | 0.1 % | 0.09 / 0.13 |
| medium #5: 11 rows, 64 x 45 m | edge | camera only | 11 / 11 | +0.9 % | -2.9 % | -2.9 % | 614 | 100 % | 0 | 0.6 % | 0.17 / 0.27 |
| large #2: 19 rows, 92 x 98 m | edge | camera only | 18 / 19 | +3.3 % | -12.1 % | -6.9 % | 1639 | 99 % | 0 | 0.3 % | 0.09 / 0.12 |
| small #5: 6 rows, 32 x 23 m | alley | perfect depth + pose | 6 / 6 | -0.1 % | +0.5 % | +0.5 % | 147 | 97 % | 0 | 0.0 % | 1.00 / 0.76 |
| small #6: 5 rows, 24 x 16 m | edge | perfect depth + pose | 5 / 5 | +0.2 % | -2.0 % | -2.0 % | 123 | 100 % | 0 | 0.0 % | 1.00 / 1.00 |
| medium #4: 11 rows, 55 x 59 m | alley | perfect depth + pose | 11 / 11 | -0.0 % | -0.4 % | -0.4 % | 712 | 100 % | 0 | 0.0 % | 1.00 / 0.94 |
| medium #5: 11 rows, 64 x 45 m | edge | perfect depth + pose | 11 / 11 | -0.0 % | -0.3 % | -0.3 % | 505 | 100 % | 0 | 0.0 % | 1.00 / 0.82 |
| large #2: 19 rows, 92 x 98 m | edge | perfect depth + pose | 19 / 19 | +0.0 % | -0.9 % | -0.9 % | 1658 | 100 % | 0 | 0.0 % | 1.00 / 0.91 |

**Held-out orchards, round 3** (generated and run after the final code was frozen):

| orchard (true size) | start | sensing | rows est / true | length err | width err | row spacing err | flown (m) | coverage | collisions | VO drift | trunk P / R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small #7: 6 rows, 33 x 27 m | alley | camera only | 6 / 6 | +2.4 % | -8.9 % | -8.9 % | 201 | 100 % | 0 | 2.4 % | 0.24 / 0.35 |
| small #8: 6 rows, 34 x 20 m | edge | camera only | 6 / 6 | -0.8 % | -8.6 % | -8.6 % | 134 | 100 % | 0 | 1.5 % | 0.21 / 0.33 |
| medium #6: 10 rows, 50 x 37 m | alley | camera only | 10 / 10 | -0.1 % | -9.4 % | -9.4 % | 345 | 100 % | 0 | 0.9 % | 0.15 / 0.23 |
| medium #7: 12 rows, 66 x 59 m | edge | camera only | 13 / 12 | +3.1 % | +1.5 % | -6.9 % | 762 | 99 % | 0 | 1.4 % | 0.06 / 0.10 |
| large #3: 19 rows, 89 x 97 m | alley | camera only | 22 / 19 | +4.6 % | +7.2 % | -8.2 % | 1449 | 100 % | 0 | 1.3 % | 0.06 / 0.09 |
| small #7: 6 rows, 33 x 27 m | alley | perfect depth + pose | 6 / 6 | +0.2 % | +0.1 % | +0.1 % | 236 | 100 % | 0 | 0.0 % | 1.00 / 0.94 |
| small #8: 6 rows, 34 x 20 m | edge | perfect depth + pose | 6 / 6 | -0.0 % | -1.1 % | -1.1 % | 146 | 100 % | 0 | 0.0 % | 1.00 / 0.90 |
| medium #6: 10 rows, 50 x 37 m | alley | perfect depth + pose | 10 / 10 | +0.0 % | -0.9 % | -0.9 % | 377 | 100 % | 0 | 0.0 % | 1.00 / 0.94 |
| medium #7: 12 rows, 66 x 59 m | edge | perfect depth + pose | 12 / 12 | +0.0 % | -0.8 % | -0.8 % | 692 | 100 % | 0 | 0.0 % | 1.00 / 0.91 |
| large #3: 19 rows, 89 x 97 m | alley | perfect depth + pose | 19 / 19 | +0.0 % | -0.3 % | -0.3 % | 1312 | 100 % | 0 | 0.0 % | 1.00 / 0.82 |

**Development orchards** (used while building the system, final code):

| orchard (true size) | start | sensing | rows est / true | length err | width err | row spacing err | flown (m) | coverage | collisions | VO drift | trunk P / R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small #0: 6 rows, 23 x 16 m | alley | camera only | 6 / 6 | +7.4 % | -0.1 % | -0.1 % | 113 | 100 % | 0 | 3.7 % | 0.41 / 0.58 |
| small #1: 5 rows, 32 x 14 m | edge | camera only | 5 / 5 | +0.4 % | -2.3 % | -2.3 % | 122 | 100 % | 0 | 1.9 % | 0.39 / 0.66 |
| small #2: 6 rows, 24 x 27 m | alley | camera only | 6 / 6 | +2.6 % | -8.4 % | -8.4 % | 205 | 100 % | 0 | 1.7 % | 0.16 / 0.24 |
| small #3: 6 rows, 21 x 27 m | alley | camera only | 7 / 6 | +16.3 % | +6.6 % | -11.2 % | 150 | 100 % | 0 | 0.9 % | 0.21 / 0.33 |
| small #4: 6 rows, 28 x 30 m | edge | camera only | 6 / 6 | +13.4 % | -9.6 % | -9.6 % | 268 | 100 % | 0 | 0.5 % | 0.15 / 0.25 |
| medium #0: 12 rows, 47 x 34 m | alley | camera only | 12 / 12 | -4.0 % | -0.0 % | -0.0 % | 350 | 100 % | 0 | 1.0 % | 0.49 / 0.60 |
| medium #1: 10 rows, 68 x 31 m | edge | camera only | 10 / 10 | +0.8 % | -1.9 % | -1.9 % | 341 | 100 % | 0 | 1.3 % | 0.09 / 0.11 |
| medium #2: 12 rows, 49 x 60 m | edge | camera only | 12 / 12 | +12.2 % | -9.4 % | -9.4 % | 509 | 100 % | 0 | 0.8 % | 0.15 / 0.19 |
| medium #3: 12 rows, 45 x 59 m | alley | camera only | 13 / 12 | +14.9 % | -2.4 % | -10.5 % | 435 | 100 % | 0 | 3.0 % | 0.10 / 0.16 |
| large #0: 19 rows, 90 x 56 m | alley | camera only | 19 / 19 | +0.8 % | -1.3 % | -1.3 % | 1041 | 100 % | 100 | 3.9 % | 0.41 / 0.46 |
| large #1: 17 rows, 118 x 55 m | edge | camera only | 19 / 17 | +0.1 % | +10.7 % | -1.6 % | 884 | 100 % | 0 | 0.3 % | 0.13 / 0.14 |
| small #0: 6 rows, 23 x 16 m | alley | perfect depth + pose | 6 / 6 | +0.0 % | -2.7 % | -2.7 % | 93 | 100 % | 0 | 0.0 % | 1.00 / 1.00 |
| small #1: 5 rows, 32 x 14 m | edge | perfect depth + pose | 5 / 5 | -41.3 % | -1.9 % | -1.9 % | 65 | 75 % | 0 | 0.0 % | 1.00 / 0.56 |
| small #2: 6 rows, 24 x 27 m | alley | perfect depth + pose | 6 / 6 | +0.1 % | -1.0 % | -1.0 % | 221 | 100 % | 0 | 0.0 % | 1.00 / 0.98 |
| small #3: 6 rows, 21 x 27 m | alley | perfect depth + pose | 6 / 6 | +0.3 % | -0.3 % | -0.3 % | 166 | 100 % | 0 | 0.0 % | 1.00 / 0.98 |
| small #4: 6 rows, 28 x 30 m | edge | perfect depth + pose | 6 / 6 | -0.1 % | +0.1 % | +0.1 % | 233 | 100 % | 0 | 0.0 % | 1.00 / 0.90 |
| medium #0: 12 rows, 47 x 34 m | alley | perfect depth + pose | 12 / 12 | +0.0 % | -0.9 % | -0.9 % | 323 | 100 % | 0 | 0.0 % | 1.00 / 0.96 |
| medium #1: 10 rows, 68 x 31 m | edge | perfect depth + pose | 10 / 10 | +0.0 % | +0.1 % | +0.1 % | 290 | 99 % | 0 | 0.0 % | 1.00 / 0.80 |
| medium #2: 12 rows, 49 x 60 m | edge | perfect depth + pose | 12 / 12 | +0.1 % | -1.4 % | -1.4 % | 552 | 100 % | 0 | 0.0 % | 1.00 / 0.92 |
| medium #3: 12 rows, 45 x 59 m | alley | perfect depth + pose | 12 / 12 | -0.1 % | -1.1 % | -1.1 % | 521 | 100 % | 0 | 0.0 % | 1.00 / 0.87 |
| large #0: 19 rows, 90 x 56 m | alley | perfect depth + pose | 19 / 19 | +0.0 % | -0.6 % | -0.6 % | 986 | 100 % | 0 | 0.0 % | 1.00 / 0.94 |
| large #1: 17 rows, 118 x 55 m | edge | perfect depth + pose | 17 / 17 | +0.0 % | +0.1 % | +0.2 % | 917 | 100 % | 0 | 0.0 % | 1.00 / 0.84 |

Large #0, camera only: the first attempt livelocked beside a trunk after 585 m (75 % of the
orchard seen) and never finished; the row above is the second attempt. Camera-only runs are
not bit-for-bit repeatable (GPU inference), so the two attempts flew different paths.

Errors are estimate minus truth. *Length*: along the rows, end trunk to end trunk.
*Width*: across the rows, between the outer row centre lines. *Coverage*: share of the
orchard area the map has observed. *Trunk P / R*: precision / recall of mapped trunks
within 0.5 m after a best rigid alignment of the whole map (map shape quality).
*Collisions*: simulation steps (0.1 s each) spent in contact with a tree.

<details>
<summary><b>Held-out round 1</b> (previous code, <code>5e0b4a2</code>): two failures, fixed in <code>06541c7</code></summary>

| orchard (true size) | start | sensing | rows est / true | length err | width err | row spacing err | flown (m) | coverage | collisions | VO drift | trunk P / R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small #3: 6 rows, 21 x 27 m | alley | camera only | 5 / 6 | -46.4 % | -56.6 % | -47.1 % | 30 | 64 % | 0 | 2.0 % | 0.34 / 0.23 |
| small #4: 6 rows, 28 x 30 m | edge | camera only | 7 / 6 | +13.1 % | +3.7 % | -13.6 % | 269 | 100 % | 0 | 1.0 % | 0.16 / 0.29 |
| medium #2: 12 rows, 49 x 60 m | edge | camera only | 12 / 12 | +5.0 % | -6.0 % | -6.1 % | 578 | 100 % | 0 | 1.4 % | 0.10 / 0.15 |
| medium #3: 12 rows, 45 x 59 m | alley | camera only | 16 / 12 | +13.2 % | +15.2 % | -15.6 % | 659 | 98 % | 0 | 2.8 % | 0.08 / 0.19 |
| large #1: 17 rows, 118 x 55 m | edge | camera only | 17 / 17 | -0.9 % | -1.6 % | -1.6 % | 807 | 100 % | 0 | 0.4 % | 0.12 / 0.13 |
| small #3: 6 rows, 21 x 27 m | alley | perfect depth + pose | 2 / 6 | -57.2 % | -79.9 % | +0.6 % | 15 | 55 % | 0 | 0.0 % | 1.00 / 0.19 |
| small #4: 6 rows, 28 x 30 m | edge | perfect depth + pose | 6 / 6 | +0.0 % | +0.1 % | +0.1 % | 261 | 100 % | 0 | 0.0 % | 1.00 / 0.90 |
| medium #2: 12 rows, 49 x 60 m | edge | perfect depth + pose | 12 / 12 | +0.2 % | -1.0 % | -1.0 % | 529 | 100 % | 0 | 0.0 % | 1.00 / 0.93 |
| medium #3: 12 rows, 45 x 59 m | alley | perfect depth + pose | 2 / 12 | -79.8 % | -91.1 % | -2.5 % | 3 | 15 % | 0 | 0.0 % | 1.00 / 0.04 |
| large #1: 17 rows, 118 x 55 m | edge | perfect depth + pose | 17 / 17 | +0.0 % | +0.1 % | +0.2 % | 917 | 100 % | 0 | 0.0 % | 1.00 / 0.84 |

* **Stopping before the orchard was seen** (small #3 in both modes; medium #3 with perfect
  sensing, after 3 m): with rows 5-6 m apart, every frontier was soon more than 5 m from a
  mapped tree. Fix: frontiers near the start count until the row spacing is measured.
* **Extra rows in wide alleys** (medium #3: 16 instead of 12; small #4: 7 instead of 6): a
  single-frame spacing estimate, biased short, was used early and the row lattice forced it
  onto the map. Fix: only close-range spacing is used, and the drone turns to collect it.

These five orchards were then used to develop the fixes, so they appear again in the
development table above, run with the final code.
</details>

![Camera-only exploration of a medium orchard, scored against ground truth](docs/images/explore_medium_map.png)
*Camera-only run on a 12-row orchard (47.5 x 34.4 m), plotted against ground truth
afterwards. Green: true path; blue dashes: the agent's own odometry; red dots: mapped
trunks; circles: true trunks; dotted box: the agent's size estimate.*

![Size estimate while flying](docs/images/explore_medium_size.png)
*The same run: the estimate of length, width and row count against distance flown.*

### Failure cases (final code)

| Run | What happened | Cause |
|---|---|---|
| large #1, #2 and #3 (round 3), camera only | 19 / 17 rows (width +10.7 %); 18 / 19 (width -12.1 %); 22 / 19 (width +7.2 %) | Flights of 0.9-1.6 km. Near the outer edges odometry drift grew past half a row spacing, so the row lattice placed part of an edge row on the next lattice line (extra rows: #1, and #3, which had 19 rows until 1.0 km and then 21 and 22), or the map shrank until two top rows merged (#2). Needs loop closure. |
| small #3, medium #3, medium #7 (round 3), camera only | 7 / 6, 13 / 12 and 13 / 12 rows | Row spacing measured 7-11 % short (wide alleys, where depth is already compressed at 4 m); a shorter spacing fits one more row into the same width. The revised explorer below miscounted all three in the same way. |
| small #1, perfect sensing | stopped with 75 % seen (length -41 %) | Free space is mapped out to 8 m but trunks only to 5 m. Looking down the rows from their last mapped trees pushed the frontier more than 5 m from any mapped tree, so it no longer counted. |
| large #0, camera only, first attempt | livelocked after 585 m | Parked next to a trunk, every new plan began with the same short hop past it, which the safety layer refused. A watchdog (`4bc91dc`) now ends such a run as "stuck". |
| large #0, camera only, second attempt | 10 s in contact with a tree | Not diagnosed: only the number of contact steps was logged. |

![Large orchard #1, camera only: an extra edge row from drift](docs/images/failure_large1_rows.png)
*Large #1, camera only (19 rows counted, 17 true). Near the top and bottom edges the
odometry (blue dashes) drifted about 2 m sideways from the true path (green), more than half
the 3.4 m row spacing, and part of each outer row was mapped one row further out.*

![Small orchard #1, perfect sensing: exploration stopped early](docs/images/failure_small1_early_stop.png)
*Small #1, perfect depth and pose: the drone mapped the right-hand 19 m of the 32 m rows and
stopped; the unknown area (grey) to the left began just over 5 m from the nearest mapped tree.*

### Tried after the freeze: a revised explorer

After the runs above, the two exploration failures were fixed on branch
[`explorer-v2`](https://github.com/dhruuvsharma/OrchardScout/tree/explorer-v2). Along the rows a
frontier now counts up to 8 m from a mapped tree, because trunks are mapped only within 5 m and
row ends kept slipping out of range. The drone leaves an inflated obstacle only by a hop that
never passes closer to a trunk than it already is, and backs out along the clearest direction
when it gets stuck twice in one place. Every contact with a tree is logged with its time and
duration. It was run, unchanged, on all 21 orchards; round 3 was its held-out set.

| | final code | `explorer-v2` |
|---|---|---|
| Perfect sensing: rows exact | 21 of 21 | 21 of 21 |
| Perfect sensing: least of an orchard seen | 75 % (small #1 stopped early) | 100 % |
| Camera only: rows exact | 15 of 21 | 15 of 21 |
| Camera only, held-out round 3: rows exact | 3 of 5 | 4 of 5 |
| Camera only: large orchards, rows exact | 1 of 4 | 4 of 4 |
| Camera only: small and medium orchards, rows exact | 14 of 17 | 11 of 17 |
| Camera only: largest row-count error | 3 | 2 |
| Camera only: median length / width error | 2.6 % / 6.6 % | 5.2 % / 4.6 % |
| Runs that stopped early, got stuck or touched a tree | 3 (small #1 stopped early; large #0 livelocked, and its re-run touched a tree) | none in 42 |

It fixed what it was built for: in 42 runs it never stopped early, never got stuck and never
touched a tree, and with perfect sensing it saw every orchard completely. With the camera it
counted the rows exactly as often as the final code (15 of 21): better on the large orchards
and on round 3, worse on the small and medium ones. Both versions miss for the same two
reasons (row spacing measured short in wide alleys; odometry drift near the edges of long
flights), and on small #3, medium #3 and medium #7 they made the same mistake. Each orchard
was flown once and camera-only runs are not repeatable, so a difference of a few orchards is
within run-to-run variation. The numbers in this README stay those of the frozen code
(commit `4848b17`; `main` has since moved on to `explorer-v2` and the realistic world);
development continues from `explorer-v2`, which removes the exploration failures with the
same row-count accuracy. What the comparison shows is where the limit now is: camera-only
row counting is held back by drift and depth, not by the explorer.

<details>
<summary><b>explorer-v2: every run</b></summary>

Development orchards and held-out round 2:

| orchard (true size) | start | sensing | rows est / true | length err | width err | row spacing err | flown (m) | coverage | collisions | VO drift | trunk P / R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small #0: 6 rows, 23 x 16 m | alley | camera only | 5 / 6 | +12.7 % | -22.4 % | -3.0 % | 94 | 100 % | 0 | 6.5 % | 0.44 / 0.51 |
| small #1: 5 rows, 32 x 14 m | edge | camera only | 5 / 5 | +5.6 % | -4.1 % | -4.0 % | 143 | 100 % | 0 | 1.2 % | 0.25 / 0.55 |
| small #2: 6 rows, 24 x 27 m | alley | camera only | 6 / 6 | +15.4 % | -7.7 % | -7.7 % | 181 | 100 % | 0 | 2.8 % | 0.15 / 0.23 |
| small #3: 6 rows, 21 x 27 m | alley | camera only | 7 / 6 | +7.4 % | +2.2 % | -14.8 % | 163 | 100 % | 0 | 4.7 % | 0.13 / 0.23 |
| small #4: 6 rows, 28 x 30 m | edge | camera only | 6 / 6 | +1.0 % | -5.2 % | -5.2 % | 181 | 100 % | 0 | 0.3 % | 0.25 / 0.28 |
| small #5: 6 rows, 32 x 23 m | alley | camera only | 6 / 6 | -0.5 % | -4.6 % | -4.6 % | 186 | 100 % | 0 | 0.5 % | 0.38 / 0.69 |
| small #6: 5 rows, 24 x 16 m | edge | camera only | 5 / 5 | +5.2 % | -5.6 % | -5.6 % | 165 | 100 % | 0 | 0.7 % | 0.31 / 0.56 |
| medium #0: 12 rows, 47 x 34 m | alley | camera only | 12 / 12 | -0.1 % | -3.7 % | -3.7 % | 377 | 100 % | 0 | 1.0 % | 0.30 / 0.38 |
| medium #1: 10 rows, 68 x 31 m | edge | camera only | 10 / 10 | +0.5 % | -0.3 % | -0.3 % | 383 | 100 % | 0 | 3.9 % | 0.56 / 0.68 |
| medium #2: 12 rows, 49 x 60 m | edge | camera only | 12 / 12 | +14.3 % | -6.5 % | -6.5 % | 626 | 100 % | 0 | 1.7 % | 0.07 / 0.10 |
| medium #3: 12 rows, 45 x 59 m | alley | camera only | 13 / 12 | +13.9 % | +1.1 % | -7.4 % | 553 | 100 % | 0 | 0.5 % | 0.09 / 0.16 |
| medium #4: 11 rows, 55 x 59 m | alley | camera only | 12 / 11 | +7.9 % | +4.2 % | -5.3 % | 765 | 100 % | 0 | 0.9 % | 0.13 / 0.20 |
| medium #5: 11 rows, 64 x 45 m | edge | camera only | 13 / 11 | +2.8 % | +15.4 % | -3.9 % | 495 | 100 % | 0 | 2.2 % | 0.16 / 0.20 |
| large #0: 19 rows, 90 x 56 m | alley | camera only | 19 / 19 | +4.0 % | +0.3 % | +0.3 % | 1195 | 100 % | 0 | 0.4 % | 0.19 / 0.26 |
| large #1: 17 rows, 118 x 55 m | edge | camera only | 17 / 17 | +1.8 % | -0.5 % | -0.4 % | 879 | 98 % | 0 | 0.4 % | 0.07 / 0.08 |
| large #2: 19 rows, 92 x 98 m | edge | camera only | 19 / 19 | +6.2 % | -5.8 % | -5.8 % | 1387 | 98 % | 0 | 1.1 % | 0.10 / 0.12 |
| small #0: 6 rows, 23 x 16 m | alley | perfect depth + pose | 6 / 6 | +0.2 % | -0.3 % | -0.3 % | 99 | 100 % | 0 | 0.0 % | 1.00 / 0.95 |
| small #1: 5 rows, 32 x 14 m | edge | perfect depth + pose | 5 / 5 | +0.0 % | -0.6 % | -0.6 % | 149 | 100 % | 0 | 0.0 % | 1.00 / 1.00 |
| small #2: 6 rows, 24 x 27 m | alley | perfect depth + pose | 6 / 6 | +0.1 % | -0.2 % | -0.2 % | 229 | 100 % | 0 | 0.0 % | 1.00 / 1.00 |
| small #3: 6 rows, 21 x 27 m | alley | perfect depth + pose | 6 / 6 | +0.3 % | +2.1 % | +2.1 % | 193 | 100 % | 0 | 0.0 % | 1.00 / 0.96 |
| small #4: 6 rows, 28 x 30 m | edge | perfect depth + pose | 6 / 6 | +0.0 % | -0.4 % | -0.4 % | 317 | 100 % | 0 | 0.0 % | 1.00 / 0.96 |
| small #5: 6 rows, 32 x 23 m | alley | perfect depth + pose | 6 / 6 | -0.0 % | -0.3 % | -0.3 % | 178 | 100 % | 0 | 0.0 % | 1.00 / 0.94 |
| small #6: 5 rows, 24 x 16 m | edge | perfect depth + pose | 5 / 5 | +0.3 % | -0.5 % | -0.5 % | 118 | 100 % | 0 | 0.0 % | 1.00 / 0.97 |
| medium #0: 12 rows, 47 x 34 m | alley | perfect depth + pose | 12 / 12 | +0.1 % | -1.2 % | -1.2 % | 383 | 100 % | 0 | 0.0 % | 1.00 / 0.95 |
| medium #1: 10 rows, 68 x 31 m | edge | perfect depth + pose | 10 / 10 | -0.0 % | -0.2 % | -0.2 % | 415 | 100 % | 0 | 0.0 % | 1.00 / 0.87 |
| medium #2: 12 rows, 49 x 60 m | edge | perfect depth + pose | 12 / 12 | +0.1 % | -0.4 % | -0.4 % | 472 | 100 % | 0 | 0.0 % | 1.00 / 0.92 |
| medium #3: 12 rows, 45 x 59 m | alley | perfect depth + pose | 12 / 12 | -0.1 % | -0.6 % | -0.7 % | 491 | 100 % | 0 | 0.0 % | 1.00 / 0.89 |
| medium #4: 11 rows, 55 x 59 m | alley | perfect depth + pose | 11 / 11 | -0.0 % | -0.2 % | -0.2 % | 709 | 100 % | 0 | 0.0 % | 1.00 / 0.94 |
| medium #5: 11 rows, 64 x 45 m | edge | perfect depth + pose | 11 / 11 | +0.0 % | -0.5 % | -0.5 % | 543 | 100 % | 0 | 0.0 % | 1.00 / 0.85 |
| large #0: 19 rows, 90 x 56 m | alley | perfect depth + pose | 19 / 19 | +0.0 % | -1.1 % | -1.1 % | 896 | 100 % | 0 | 0.0 % | 1.00 / 0.93 |
| large #1: 17 rows, 118 x 55 m | edge | perfect depth + pose | 17 / 17 | -0.0 % | -0.2 % | -0.2 % | 929 | 100 % | 0 | 0.0 % | 1.00 / 0.88 |
| large #2: 19 rows, 92 x 98 m | edge | perfect depth + pose | 19 / 19 | +0.0 % | -1.3 % | -1.3 % | 1496 | 100 % | 0 | 0.0 % | 1.00 / 0.92 |

Held-out round 3:

| orchard (true size) | start | sensing | rows est / true | length err | width err | row spacing err | flown (m) | coverage | collisions | VO drift | trunk P / R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small #7: 6 rows, 33 x 27 m | alley | camera only | 6 / 6 | -2.5 % | -7.9 % | -7.9 % | 247 | 100 % | 0 | 0.4 % | 0.14 / 0.24 |
| small #8: 6 rows, 34 x 20 m | edge | camera only | 6 / 6 | -2.0 % | -4.7 % | -4.7 % | 178 | 100 % | 0 | 1.8 % | 0.13 / 0.22 |
| medium #6: 10 rows, 50 x 37 m | alley | camera only | 10 / 10 | +3.8 % | -4.2 % | -4.2 % | 387 | 100 % | 0 | 1.1 % | 0.10 / 0.17 |
| medium #7: 12 rows, 66 x 59 m | edge | camera only | 13 / 12 | +6.8 % | -2.0 % | -10.1 % | 905 | 99 % | 0 | 1.9 % | 0.06 / 0.10 |
| large #3: 19 rows, 89 x 97 m | alley | camera only | 19 / 19 | +6.2 % | -4.8 % | -4.8 % | 1249 | 100 % | 0 | 0.5 % | 0.06 / 0.08 |
| small #7: 6 rows, 33 x 27 m | alley | perfect depth + pose | 6 / 6 | +0.1 % | -1.5 % | -1.5 % | 237 | 100 % | 0 | 0.0 % | 1.00 / 0.87 |
| small #8: 6 rows, 34 x 20 m | edge | perfect depth + pose | 6 / 6 | -0.7 % | -2.6 % | -2.6 % | 161 | 100 % | 0 | 0.0 % | 1.00 / 0.92 |
| medium #6: 10 rows, 50 x 37 m | alley | perfect depth + pose | 10 / 10 | +0.0 % | -1.2 % | -1.2 % | 352 | 100 % | 0 | 0.0 % | 1.00 / 0.90 |
| medium #7: 12 rows, 66 x 59 m | edge | perfect depth + pose | 12 / 12 | -0.0 % | -0.4 % | -0.4 % | 705 | 100 % | 0 | 0.0 % | 1.00 / 0.82 |
| large #3: 19 rows, 89 x 97 m | alley | perfect depth + pose | 19 / 19 | +0.1 % | -0.9 % | -0.9 % | 1243 | 100 % | 0 | 0.0 % | 1.00 / 0.81 |
</details>

### Component checks

* **Monocular depth** (`scripts/eval_depth.py`, 16 frames, medium orchard). The raw
  network's scale is ~5x off at drone height (AbsRel ~3.9). After the ground-plane rescale,
  AbsRel is 0.09 at 0-2 m, 0.12 at 2-5 m, 0.14 at 5-10 m and 0.3-0.5 beyond 10 m, so trunks
  and obstacles are mapped only within 5 m and free space within 8 m.
* **Visual odometry alone** (`scripts/eval_vo.py`, three alleys of a medium orchard, 171 m,
  no map-based correction): ATE 0.58 m, final error 0.30 m, heading error 1.7 deg with
  network depth; 0.10 m / 0.18 m / 0.1 deg with simulator depth.

![RGB, ground-truth depth, rescaled prediction and relative error](docs/images/depth_eval.jpg)
*RGB | ground-truth depth | prediction after rescaling | relative error (blue 0 %, red >= 50 %).*

## Realistic world (development)

Everything above is the classic world: flat ground, one tree size per orchard, nothing but
trees. The realistic world (developed on branch `realism`) adds what a real orchard flight has, and
the agent got new filters to cope with it. These are development results (orchards used
while building it), not a held-out round, and the classic world and the numbers above are
unchanged.

**What the realistic world adds** (`--world realistic`; same rows and trunk positions as the
classic orchard of the same seed):

* uneven ground: a hillside of 0-3 deg, rolling relief of 0.2-1.0 m and bumps of a few
  centimetres; the drone holds 1 m over it with a lagging, noisy rangefinder altitude hold;
* trees of three sizes, defined by trunk diameter (small < 14 cm <= medium < 24 cm <=
  large), mixed as in a real orchard: a main planting, sometimes a second block of another
  age, young replants and old survivors;
* bushes in the tree lines, alleys and headlands, grass tufts, and low branches with leaf
  clusters hanging down to 0.85-1.3 m, inside the flight height;
* wind of 0-3 m/s with gusts (a residual drift the flight controller does not remove, and a
  lean into the wind), a yaw disturbance, one control period of latency, 2 % dropped frames;
* camera effects: auto-exposure with lag, motion blur from yaw rate, sensor noise,
  vignetting; random sun direction, or an overcast grey sky.

**What the agent adds:**

* **Tree size.** The trunk silhouette is found in the image (depth finds the trunk, the
  strongest intensity edges give its sides) and the subtended angle plus the depth range
  gives the diameter: median error 5 % with network depth, 2 % with perfect depth
  (`scripts/eval_trunks.py`). Each tree's class is the median of its measurements.
* **Bushes are not trees.** A bush passes the trunk test (a compact column of points), and
  in the first realistic runs bushes added rows and stretched them. Clusters that are green
  in the image (bark is grey-brown) or wider than 0.5 m are now treated as obstacles.
* **Hazard grid** for bushes, branches and leaves: points 0.55-1.45 m above a ground
  surface fitted in every frame (the altitude hold follows the terrain), within 4 m, with
  evidence over several frames. A ray clears only the cells where it passes at that height,
  so rays to the ground under a branch do not erase it. The explorer plans around hazards
  and stops in front of them.
* **Overcast skies.** The colour rule for the sky missed a grey sky completely; bright,
  grey, untextured regions that reach the top of the image or lie above the horizon are now
  sky too (missed sky 0.5 %).
* **GPU temperature.** Every run throttles above 62 C and pauses at 66 C until 60 C, and
  `tools/gpu_watchdog.py` suspends all runs together at 65 C, so the GPU stays below 70 C
  (peak 67 C with four runs). Depth runs in fp16 on this GPU: the same trunk results as fp32
  at half the time and heat.

**Results** (code 5ef9ca4, `runs/realism_v2`; camera only unless stated):

| orchard (true size) | sky, wind | rows est / true | length err | width err | flown (m) | contacts | size class right (classified) | obstacles seen within 4 m marked |
|---|---|---|---|---|---|---|---|---|
| small #0: 6 rows, 23 x 16 m | sun, 2.3 m/s | 6 / 6 | +7.6 % | -2.2 % | 131 | 0 | 90 % (89 / 125) | 18 % |
| small #0: 6 rows, 23 x 16 m | overcast, 2.3 m/s | 6 / 6 | +2.0 % | -3.2 % | 138 | 2 (trunk, branch; 0.1 s each) | 93 % (115 / 149) | 14 % |
| small #1: 5 rows, 32 x 14 m | sun, 0.6 m/s | 5 / 5 | +8.6 % | -0.5 % | 161 | 0 | 98 % (79 / 104) | 59 % |
| small #2: 6 rows, 24 x 27 m | sun, 1.9 m/s | 6 / 6 | +1.6 % | -3.1 % | 211 | 0 | 84 % (96 / 133) | 41 % |
| medium #0: 12 rows, 47 x 34 m | sun, 2.3 m/s | 12 / 12 | +2.7 % | -1.1 % | 414 | 13 (11 branch, 2 trunk) | 77 % (355 / 491) | 26 % |
| small #0-#2, perfect depth + pose | | 6/6, 5/5, 6/6 | -0.4 to +0.1 % | -2.0 to +2.2 % | 126-177 | 1 (bush, 0.1 s) | 98-100 % | 100 % |
| medium #0, perfect depth + pose (a7d2706) | sun, 2.3 m/s | 12 / 12 | +0.1 % | +0.2 % | 507 | 0 | 100 % (291 / 342) | 95 % |

Rows were counted exactly in all five camera-only runs. *Contacts*: contact events
(consecutive steps against one object). *Classified*: mapped trees with at least two
diameter measurements; the mapped tree count includes duplicates from odometry drift, as in
the classic world.

**Weak points, as measured:**

* Hazards from monocular depth. With perfect depth every bush and branch seen within 4 m is
  marked; with the network only 14-59 %. Approaching 21 low branches head-on, the network
  marked 12 (perfect depth: 21, all at 4 m). Small leaf clusters and thin branches get the
  depth of the canopy behind them. Most contacts are with low branches. Contact
  diagnostics showed the worst ones were the drone pressing on at full commanded speed
  into a branch or bush dead ahead, in view, but placed 0.5-2 m too far (19.6 s against one
  branch). **Bump detection** (1c7855f) now notices forward commands without odometry
  motion, puts a hazard ahead, backs off and replans: on medium #0, 18 contact events
  totalling 2.6 s (longest 0.5 s), against 15 totalling 29.8 s without it; 12/12 rows in
  both; no false bump on small #2. The drone still touches what the camera misses. Keeping
  to the alley centre (`--near-tree-cost`) did not help in one run. A forward rangefinder
  or a learned obstacle segmentation are the next candidates.
* Trees classified: only 60-75 % of mapped trees get the two close diameter measurements a
  class needs.
* Trunk fusion: an information-form fusion (bearing-precise, range-uncertain detections,
  triangulated across views) is better in unit tests but was no better in flight on three
  classic orchards, so the range-weighted mean stays the default (`--fusion info` keeps it).

## 3-D map, image filters and the drone link (development)

The drone now builds a **3-D world of cubes** from its video, coloured by height, and the
whole system runs as a real drone would: the drone only streams video and telemetry, and
a **ground station** computer runs every model and sends the commands back over a
network link. A third, more detailed simulated world (**farm**) tests it. Development
results (orchards used while building it), not a held-out round; the worlds and numbers
above are unchanged.

**Video** (3.5 min, 1080p): [`docs/media/orchardscout_update.mp4`](docs/media/orchardscout_update.mp4).
The farm world, the drone / ground-station link, then one full flight over emulated Wi-Fi
(farm small #2) as the ground station saw it: the received camera image, depth and seven
filter images, the 3-D world as it is built, the 2-D map and every number (link, odometry,
filters, estimate, time per step, GPU temperature; truth only in grey "truth" lines), the
finished 3-D world in three colourings, and the results below. Recorded with
`ground_station.py --record` and composed by `make_update_video.py`.

![3-D map of a farm-world orchard built from the drone's video](docs/images/map3d.jpg)
*Farm small #0, camera only, flown over the UDP link (DA2 Small): 10 cm cubes coloured by
height, the flight path in pink. The shed is at the bottom
left, the fence at the top; odometry drift shows as doubled rows in the middle.*

![Farm world: crown forms, seasons, clutter, a tractor, per-pixel classes](docs/images/farm_world.jpg)
*Farm world, onboard camera: globe, central-leader and open-vase crowns, autumn and bare
winter trees, bushes and weeds, a parked tractor, per-pixel classes (third image below),
and the chase view of an alley.*

**The farm world** (`--world farm`, same rows and trunk positions as the classic orchard
of the same seed):

* gentler ground than the realistic world (0-1.5 deg slopes, 5-30 cm of relief, sampled
  every 10 cm), with the marks of orchard work: berms under the rows, wheel ruts in the
  alleys, sometimes a drainage ditch; soil strips with ragged edges, a gravel track;
* procedural trees with many more polygons: trunks with a root flare and taper, scaffold
  and secondary branches, crowns of lumpy leaf clusters with gaps; one crown form per
  planting block (central leader, globe, open vase), one season per orchard (summer,
  autumn, bare winter trees), fruit, low branches; small / medium / large trees mixed as in
  the realistic world;
* bushes, weeds, grass tufts, rocks and pruning debris; a boundary on 1-3 sides (dry-stone
  wall, wooden fence, wire fence or hedge), a shed with a water tank, fruit bins, a parked
  tractor, trellis posts with 3 mm wires (20 % of orchards), drip lines, hills on the
  horizon;
* every pixel of the camera has a known class (sky, ground, trunk, branch, foliage,
  undergrowth, structure, rock), and every surface is known, so the 3-D map can be scored.

**The 3-D map** (`orchardscout/voxels.py`): 10 cm voxels, each with an occupancy
probability, its mean camera colour and a class. Every frame, the depth points within 7 m
add evidence to their voxels (less with range, because monocular depth error grows with
range), and voxels in front of what the camera sees are cleared, but only if every pixel
they cover sees past them, so a thin branch is not erased by a view through the gaps
around it. A voxel counts as occupied after two frames agree. Output: an interactive HTML
viewer (cubes coloured by height, by camera colour or by class, with the flight path),
GLB and PLY meshes for Blender / MeshLab, and a still image.

**Image filters** (`orchardscout/filters.py`, ~35 ms per frame, no extra network): image
quality (blur, exposure), contrast equalisation (CLAHE), vegetation indices from RGB
(excess green, ExG - ExR), surface normals from depth, height above the ground per pixel,
vertical edges, optical flow with its divergence (things coming closer expand) and depth
from motion parallax. A rule-based labeller combines them into the eight classes, which
colour the voxels.

**The link** (`orchardscout/link/`): the drone sends H.264 video (or JPEG) in UDP
datagrams plus telemetry (rangefinder height, attitude, battery); the ground station runs
depth, odometry, the 2-D and 3-D maps, the filters and the explorer, and returns a velocity
command stamped with the frame it was computed from. A Wi-Fi emulator adds delay, jitter,
burst loss and a bandwidth limit. In lockstep mode the simulation waits for each command
(any model, however slow, reproducible); in real-time mode it runs on the clock and the
drone hovers when commands stop. The same ground station takes a DJI / Ryze Tello (its
Wi-Fi SDK; written to the documentation, **not yet tested on a drone**) or a video file
(the phone test).

**Results** (development; farm world, camera only unless stated):

*3-D map on a scripted flight* (`eval_3d.py`, small #2, two alleys, 574 frames; scores at
0.2 m: precision = map cubes near a true surface, recall = seen true surfaces that were
mapped):

| depth / pose | precision | recall | F | F at 0.1 m / 0.3 m | trunks P / R | depth ms |
|---|---|---|---|---|---|---|
| perfect / perfect | 0.92 | 0.82 | 0.86 | 0.64 / 0.93 | 0.94 / 0.96 | - |
| DA2 Small / perfect | 0.77 | 0.75 | 0.76 | 0.53 / 0.83 | 0.39 / 0.49 | 37 |
| DA2 Small / own odometry | 0.77 | 0.73 | 0.75 | 0.54 / 0.83 | 0.37 / 0.43 | 37 |
| DA2 Base / perfect | 0.77 | 0.74 | 0.76 | 0.46 / 0.85 | 0.46 / 0.47 | 58 |
| DA2 Large / perfect | 0.84 | 0.79 | 0.81 | 0.59 / 0.89 | 0.51 / 0.63 | 123 |

The map is limited by monocular depth, worst on trunks, whose depth the network smears
into the background at their edges. Drawing the mapped trunks as solid columns raises
trunk precision from 0.39 to 0.49 (F 0.760 to 0.765) and is used for the exported world.
24 settings of range and evidence were tried on a recording; the defaults scored best.
The surface scores barely change with the odometry's 0.6 m error, because that error runs
along the rows, where repeated trees and flat ground hide it: a limit of the score.

*Full autonomous flights over the link* (`run_networked.py`, lockstep, DA2 Small):

| orchard | link | rows est/true | length err | width err | flown | contacts | 3-D map P / R / F | command latency |
|---|---|---|---|---|---|---|---|---|
| small #0 (globe, summer) | loss-free | 6 / 6 | +16.4 % | +8.7 % | 213 m | 3 (0.3 s, wires) | 0.80 / 0.58 / 0.67 | 219 ms |
| small #2 (vase, summer) | loss-free | 6 / 6 | +15.6 % | +2.6 % | 406 m | 13 (1.8 s) | 0.72 / 0.67 / 0.69 | 203 ms |
| small #1 (leader, summer) | emulated Wi-Fi | 6 / 5 | +20.6 % | +2.6 % | 138 m | 0 | 0.65 / 0.64 / 0.65 | 422 ms |
| small #2 (vase, summer), video flight | emulated Wi-Fi | 6 / 6 | +11.2 % | +8.1 % | 216 m | 0 | 0.71 / 0.68 / 0.69 | 297 ms |
| small #1, real time at half speed | loss-free | 7 / 5 | +44.5 % | +53.8 % | 329 m | 8 (1.3 s) | 0.73 / 0.61 / 0.66 | 344 ms |
| small #0, DA2 Large | loss-free | 8 / 6 | +61.3 % | +51.7 % | 196 m | 20 (3.5 s) | 0.72 / 0.70 / 0.71 | 3203 ms |
| small #0 in process (no link) | - | 6 / 6 | +27.7 % | +5.3 % | 137 m | 0 | - | - |
| small #2 in process (no link) | - | 6 / 6 | +7.3 % | +2.7 % | 287 m | 1 (0.1 s, trunk) | - | - |

Emulated Wi-Fi is 30 +- 10 ms, 1 % datagram loss in short bursts and 8 Mbit/s: 10 % of
the frames lost at least one datagram, and every one was resent and decoded (689 resends;
the median command latency includes those waits). The first Wi-Fi flights had stopped after
two frames: a lost key frame left every later frame undecodable while the drone waited in
lockstep; resending unanswered frames and key frames on request fixed it. *Contacts* were
mostly trellis and fence wires. With DA2 Large (small #0) the flight failed: the odometry
drifted (median position error 7.6 m), 8 rows for 6 and 20 contacts, although the same
model gives the best 3-D map on a fixed route; one flight, cause not analysed yet. The
medium orchard over Wi-Fi stopped after 86 frames because of a test-harness bug (time frozen
by the GPU-temperature watchdog was counted as waiting; fixed) and is still to be re-run.

**Weak points, as measured:**

* The farm world is much harder than the others for the camera pipeline: odometry drifts
  2.9 % of the distance flown (small #0), and the row length comes out 16-28 % long, with
  or without the link. With perfect depth, every false trunk was a trellis post standing in
  a tree row; posts 0.8 m beyond the last trees also lengthen the rows. Telling posts from
  trees, and better odometry for thin trunks and lumpy crowns, are next.
* Wires (trellis, fences; 3 mm) are invisible to the camera: most contacts in these flights
  were wires.
* The drone holds 1 m over the ground straight below it, often a wheel rut, while depth is
  scaled to the ground ahead: depth comes out ~3 % long.
* Rule-based labels (`eval_filters.py`, small #2, camera only): pixel accuracy 0.87; sky
  0.85, ground 0.83 and foliage 0.91 IoU, trunk 0.45, undergrowth 0.22, branch 0.17,
  structure 0.15. Branches, structures and rocks need a learned segmentation. Depth from
  motion parallax was less accurate than the network on the same pixels (10 % against 4 %
  median error), so it stays a separate cue.
* In real-time mode the ground computer must keep up: here a frame takes ~0.2 s (depth,
  odometry, maps, voxels, filters), so at half speed it already skips frames and the
  estimate degrades (7 rows for 5). DA2 Large, the most accurate depth, takes 0.12 s alone.


**Models.** `--model` picks the depth network: Depth Anything V2 Small (default), Base or
Large (metric outdoor), or Depth Anything 3 Metric Large (2025, Apache 2.0). DA2 Large gives
the best 3-D map (F 0.81 against 0.76) at 3x the time; DA3 measured worse on these
simulated frames (6.7 % median depth error even with a perfect scale, against 4.3 % for
DA2 Small) and its nearest ground is bent, which breaks the ground-plane scale; it may do
better on real footage. Models download with `tools/fetch_model.py` (resumable; this PC's
Wi-Fi breaks long downloads). Isaac Lab was not used: it needs at least an RTX 3070 and
32 GB of RAM.

```
python scripts/run_networked.py --world farm --size small --seed 0 --out runs/net         # drone + ground station
python scripts/run_networked.py --world farm --size small --seed 1 --wifi --out runs/net  # emulated Wi-Fi
python scripts/sim_drone.py --world farm --seed 0 & python scripts/ground_station.py --show # two terminals
python scripts/calibrate_camera.py board.mp4 --cols 9 --rows 6 --square 0.025 --out phone.json
python scripts/ground_station.py --link video --video walk.mp4 --calib phone.json        # recorded video
python scripts/make_map_page.py runs/net/net_farm_small0_lockstep --out map.html          # shareable 3-D page
python scripts/run_networked.py --world farm --size small --seed 2 --wifi --out runs/video -- --record runs/video/rec
python scripts/make_update_video.py --record runs/video/rec --flight runs/video/net_farm_small2_lockstep_wifi  # dashboard video
python scripts/eval_3d.py --size small --seed 2 --alleys 2 --pose gt                     # 3-D map vs truth
python scripts/eval_filters.py --size small --seed 2 --alleys 2                          # filters vs truth
```

## Real FPV footage: a banking camera (test)

The first real video through the ground station: a 16.5 s FPV clip from YouTube Shorts (not
ours, so neither the clip nor the video made from it is in this repository). A racing drone
flies through a dense spruce forest: 720 x 1280 portrait, 30 frames/s, heavy motion blur
near a tree at 5-6 s, a caption burned into the first 1.9 s, an unknown camera, and roll of
up to 69 degrees as it banks. There is no ground truth for this clip, so nothing below is
scored against truth.

**The tilt problem.** The pipeline assumes a level camera: the ground plane (for the depth
scale) is fitted in the bottom band of the image and checked against the expected 'up', the
sky rule uses a horizon row, and the depth network was trained on upright images. A
banking drone breaks all three.

**The fix: roll from the trees** ([`attitude.py`](orchardscout/attitude.py),
`ground_station.py --link video --level roll`):

* Trunks are vertical, so their line segments (LSD) meet at the vertical vanishing point,
  which is world 'up' in the camera frame. Each segment and the camera centre span a plane;
  'up' lies in every trunk segment's plane (RANSAC over pairs near the predicted up, then
  least squares). The roll does not depend on the focal length; the pitch does.
* Between frames, the rotation from tracked corners (essential matrix) predicts the next
  'up', like a gyro: it carries the estimate through blur and views with few trunks. A
  complementary filter pulls the prediction towards the trunk measurement, more strongly
  the more line length supports it.
* Each frame is rotated about its centre by the roll: an exact virtual rotation of the
  camera, valid for any scene. Pixels left without image (the corners) are marked invalid
  and get no depth, no features and no map updates. The pitch is kept, because the
  per-frame ground plane already follows it (`--level full` would also fix the pitch).
* The burned-in caption is filled in from its surroundings and ignored
  (`--mask x0,y0,x1,y1,t0,t1`). `--no-rows` switches off the row priors (row compass and
  lattice), which mean nothing in a forest.

![Roll and pitch of the FPV clip, estimated from the images](docs/images/fpv_attitude.png)

**Runs** (`runs/fpv_test`; every frame, 360 x 640, assumed vertical field of view 70
degrees and flight height 1.0 m, camera pitch 9 degrees down):

| run | depth model | roll from trunk lines | odometry lost | path (own estimate) | trees mapped | 3-D cubes | depth per frame |
|---|---|---|---|---|---|---|---|
| 1 (development, before 6d8090b) | DA2 Small | 93 % of frames | 3 of 495 | 14 m | 3 | 42,639 | 62 ms |
| 2 (code of 6d8090b) | DA2 Large | 93 % | 1 of 495 | 43 m | 39 | 114,554 | 356 ms |
| 3 (95e0aff, map box off) | DA2 Large | 93 % | 1 of 495 | 43 m | 39 | 114,554 | 364 ms |

* **Attitude:** roll -69 to +38 degrees (median |roll| 8), pitch -35 to +12 degrees. In the
  7 % of frames with too few trunk lines (mostly the blurred near-miss) the frame-to-frame
  rotation carried the estimate. The levelled frames we looked at show upright trunks.
* **Depth:** Depth Anything V2 Small, our simulator default, gave an almost flat depth map
  on this footage, and with it the odometry crawled (14 m in 16.5 s) and the heading swung
  round. On three levelled frames, the ratio of far to near depth (98th to 2nd percentile)
  was 1.5-4.2 for DA2 Small, 1.7-8.5 for DA3 Metric Large and 3.4-20 for DA2 Large; only
  DA2 Large shows the trunks, the ground sloping away and the far forest clearly. It costs
  0.36 s per frame here (the GPU guard paced the runs, peak 64-66 C; 18 min for the
  clip).
* **Repeatability:** runs 2 and 3 gave identical numbers.
* **Scale is not measured.** It rests on the assumed 1 m flight height and the guessed field
  of view. The mapped trunks come out 11 cm wide (median, 29 measured) and 1.1 m from their
  nearest neighbour: small for this stand, so the drone probably flew higher and faster than
  the 2.6 m/s the estimate implies.
* **Unverified:** the estimated path turns almost fully round during the near-miss (5-7 s),
  in heavy blur. It may be real or partly drift; nothing in the clip can tell.
* **Unit tests** (`tests/test_attitude.py`, synthetic trunk images at known attitudes):
  roll and pitch within 1.5 degrees for rolls up to 50 degrees, tracking through a banking
  turn, levelling leaves zero roll and keeps the pitch, and invalid pixels never reach depth,
  features or maps.

![3-D map of the forest clip (cubes coloured by height; magenta: the estimated path)](docs/images/fpv_map3d.jpg)

```
python scripts/ground_station.py --link video --video fpv.mp4 --every 1 --width 360 --vfov 70 --level roll --pitch 9 --no-rows --no-explore --model da2-large --record runs/fpv/rec --out runs/fpv
python scripts/make_fpv_video.py --record runs/fpv/rec --prefix runs/fpv/ground --video fpv.mp4 --out runs/fpv/fpv.mp4  # dashboard video
```

Next: our own footage, with a calibrated camera and a logged IMU and height (the phone test,
then a Tello), so that scale and path can be checked.

## How it works

```
RGB ─► Depth Anything V2 (metric) ─► ground-plane rescale ─► metric depth ─┬─► visual odometry (KLT + PnP)
  │                                  (known 1.0 m height)                   │         │ pose
  └─► sky, depth-ramp and "rising ground" masks ───────────────────────────┘         ▼
                                                                    trunk detection + occupancy grid
                    drift correction from orchard structure  ◄──────┘        │
                    (row compass, row lattice, landmark re-sighting)         ├─► frontier explorer ─► velocity
                                                                             └─► size estimate (rows, spacing, extent)
```

* **Depth and scale** (`depth.py`, `scale.py`, `perception.py`). Every frame a RANSAC plane
  is fitted to the bottom 12 % of the image and depth is rescaled so the camera sits 1.0 m
  above it. The band is narrow on purpose: the network compresses depth with distance even
  on flat ground, and a wider band biased odometry scale by ~4 %. Sky is masked by colour;
  pixels on depth ramps (the network blurs depth edges) are masked; for odometry, open
  grass that the network bends upwards ("rising ground") is masked too.
* **Visual odometry** (`vo.py`). Shi-Tomasi corners spread over a grid, tracked frame to
  frame with pyramidal Lucas-Kanade (seeded by a constant-velocity prediction,
  forward-backward checked); pose from PnP + RANSAC against the keyframe's 3-D points, then
  Levenberg-Marquardt. Local tracking avoids mismatches between look-alike trees. The
  ground plane gives gravity and height every frame, so only x, y and heading can drift.
* **Mapping** (`mapping.py`). A 2-D occupancy grid at flight height: every visible point
  frees the line of sight to it (trunks are the only obstacles at flight height and would
  block the ray). Obstacles come only from *trunk detections*: compact vertical clusters
  0.25-1.45 m above ground and within 5 m, corrected for seeing only the trunk's front half.
* **Drift correction from orchard structure.** *Row compass:* rows are straight and
  parallel, so straight lines of recently seen trees (RANSAC, >= 3 trees) must keep the
  orientation frozen from the first mapped trees; the heading is pulled back to it.
  *Row lattice:* rows are evenly spaced, so row lines seen now must fall on the lattice;
  the residual (modulo the row spacing, once it has been measured up close) corrects the
  sideways position. *Landmark re-sighting:*
  trunks seen again pull the position back (translation only).
* **Size** (`size_estimation.py`). Grid orientation from tree lines; which axis the rows
  run along is decided by the smaller in-line spacing; rows are peaks of the trees'
  cross-row coordinate; length from runs of >= 3 trees per row; row and tree spacing from
  trunks seen within 4 m over a few seconds (where depth is accurate), and from nothing
  else: until there are enough of these measurements, no spacing is used at all; width =
  (rows - 1) x spacing.
* **Exploration** (`explore.py`). 360-degree look-around, then nearest-frontier
  exploration on a 0.4 m planning grid (Dijkstra; inflated obstacles; unknown space
  passable at a cost; cells far from trees cost more, because monocular depth and odometry
  are worst over open grass). A frontier counts only within max(5 m, 1.5 row spacings) of
  a mapped tree, so open field beyond the outer rows stops attracting the drone. Until the
  row spacing has been measured, frontiers within 12 m of the start count too, and on
  reaching a goal the drone turns a full circle (at most every 8 m) so both neighbouring
  rows come within close range. When no frontier counts any more, the drone looks around
  once more and stops. A safety layer backs away from or stops short of any trunk seen at
  least twice.

## Engineering notes: what did not work, and why

* **fp16 is 3-4x slower than fp32** on a GTX 1650 (no tensor cores).
* **A wide ground band** (bottom 28 %) biased depth 3-5 % short at 0-4 m in flight.
* **Joint fit of scale + depth compression + plane tilt** was not identifiable. Dropped.
* **Snapping ground pixels to the fitted plane** tied every ground point's error to the
  per-frame plane tilt and made heading drift worse.
* **Raw points as obstacles:** over open grass the network bends the ground upwards and the
  whole field became "obstacles". Only trunk-shaped clusters mark obstacles now.
* **Rotation from a few landmarks** random-walked the heading; so did a compass based on
  nearest-neighbour directions during exploration (few trees, odd viewpoints). Robust line
  fits fixed the compass.
* **Flying around the outside** of the orchard (cheapest for the planner) is where depth
  and odometry are worst; paths now prefer staying near trees.
* **Spacing measured in single frames** was 8-16 % short in wide alleys (both rows only
  fit in the image from ~4.5 m, where depth is compressed). Measuring from close trunks
  over a short window fixed it, but held-out round 1 showed that even falling back to
  single-frame values *early in a run* did harm: the row lattice forced the short spacing
  onto the map and created extra rows (16 instead of 12). Now nothing uses the spacing
  until enough close-range measurements exist, and the drone turns to collect them.
* **Stopping before the orchard was seen.** Free space is mapped out to 8 m but trunks only
  to 5 m. With rows 5-6 m apart, after the first look-around every frontier lay more than
  5 m from any mapped tree, so the explorer reported the orchard explored after 3-15 m
  (round 1, even with perfect sensing). Frontiers near the start now count until the row
  spacing is known.
* **Choosing the row axis early** from a small map could pick the wrong axis when tree
  spacing is close to row spacing; it is now revisited until clear.
* **A fixed 5 m relevance radius** missed an outer row when rows were 5.4 m apart. The
  radius now scales with the measured row spacing. This makes the drone fly longer near the
  edges, which costs some accuracy in camera-only runs (more distance, more drift).

## Simulator

[MuJoCo](https://mujoco.org). The original plan was Isaac Lab on Isaac Sim, but Isaac Sim
needs an RTX GPU and the development machine had a GTX 1650 (4 GB); the current one (RTX
2060 SUPER, 8 GB, 16 GB RAM) is still below Isaac Sim 5's minimum (RTX 3070, 32 GB RAM). The
agent only receives RGB frames, so perception, mapping and exploration do not depend on the
simulator. The realistic world (above) adds terrain (`terrain.py`), tree classes, bushes and
branches (`orchard.py`) and flight and camera effects (`sim.py`, `RealismConfig`).

* **Orchard** (`orchard.py`, `textures.py`): rows along one axis, trunks as cylinders,
  crowns as three overlapping ellipsoids, a bare-soil strip under each row, open grass
  around; textures are procedural noise, no downloaded assets.
* **Drone** (`sim.py`): velocity-commanded, acceleration-limited body with yaw at a fixed
  altitude below the canopy; roll and pitch follow acceleration through a first-order
  attitude lag, plus noise. Collisions are checked exactly against trunks and crowns.

| Parameter (drawn per episode) | Range |
|---|---|
| Rows | 4-20 (presets: small 4-6, medium 8-12, large 14-20) |
| Row length | 20-120 m (small 20-35, medium 40-70, large 80-120) |
| Row spacing | 3-6 m |
| Tree spacing in a row | 1.5-4 m, and at most 0.8 x row spacing |
| Trunk radius / canopy base | 7-15 cm / 1.7-2.3 m (flight height 1.0 m) |
| Missing trees / position jitter | 5 % / 12 cm (std) |
| Start | random alley, or 2-5 m outside a random edge; heading uniform |

## Reproduce

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or the CPU build
pip install -r requirements.txt

python scripts/check_env.py                                            # versions, GPU, render test
python scripts/run_explore.py --size medium --seed 0 --video           # one autonomous run
python scripts/run_explore.py --size medium --seed 0 --depth gt --pose gt   # perfect-sensing bound
python scripts/summarize.py runs/explore --out runs/explore/summary    # results table
python scripts/eval_depth.py --size medium --seed 1                    # depth vs ground truth
python scripts/eval_vo.py --size medium --seed 2 --alleys 3            # odometry, scripted flight
python scripts/run_explore.py --world realistic --size small --seed 0  # realistic world
python scripts/eval_trunks.py --world realistic --size small --seed 1  # trunk position, size
python tools/gpu_watchdog.py --match run_explore --pause-at 65         # during batches
pytest                                                                 # 99 tests
```

On a GTX 1650 the camera-only agent runs at ~2-3 steps per second with three runs sharing
the GPU (the depth network takes ~135 ms per frame): 12-20 minutes for a small orchard,
35-70 for a medium one and 1-2.5 hours for a large one. Headless
Linux: set `MUJOCO_GL=egl` or `osmesa`.

## Repository layout

```
orchardscout/
  orchard.py, textures.py   procedural orchard (ground truth) + MuJoCo geometry and textures
  sim.py                    MuJoCo scene, flight model, cameras, collisions
  depth.py, scale.py        monocular metric depth; scale from the ground plane
  terrain.py, trees.py      uneven ground; tree size classes (by trunk diameter)
  farm.py, treegen.py       the farm world: procedural trees, clutter, walls, fences, sheds
  scene.py                  solids (collisions, truth) and render meshes with classes
  masks.py, perception.py   sky / depth-ramp masks; per-frame front end
  trunk_vision.py           trunk diameter (and bush colour check) from the image
  hazards.py                bushes, branches and other non-trunk obstacles at flight height
  thermal.py                GPU temperature guard
  vo.py                     visual odometry
  mapping.py                occupancy grid, trunk landmarks, drift correction, spacing
  size_estimation.py        rows, spacing and extent from trunk positions
  explore.py, control.py    frontier explorer with safety layer; path follower
  agent.py                  the perception and mapping pipeline, in one step() call
  voxels.py, export3d.py    3-D voxel map; HTML viewer, GLB / PLY meshes, still image
  filters.py                image filters and rule-based labels
  record.py                 flight recorder: every panel and number, for the dashboard video
  attitude.py               roll and pitch from trunk lines; levelled frames (banking video)
  eval3d.py                 3-D map scores against the farm world's surfaces (evaluation)
  link/                     drone <-> ground station: UDP framing, Wi-Fi emulation, H.264,
                            simulated drone, ground side, Tello, video file
  geometry.py, metrics.py, viz.py
scripts/   run_explore, summarize, make_video, build_writeup, eval_depth, eval_vo, eval_mapping,
           sim_drone, ground_station, run_networked, summarize_net, eval_3d, eval_filters,
           sweep_voxels, make_update_video, make_fpv_video, ...
tools/     gpu_watchdog, fetch_model (resumable model download), kb (knowledge graph)
tests/     104 tests (layout, geometry, simulator, realism, farm world, scale, VO, mapping,
           trunk fusion, hazards, voxels, filters, link, recorder, attitude, size, explorer,
           thermal guard)
docs/      figures, demo video, one-page write-up
```

## Limitations and next steps

* Simulation, with rasterised rendering; the only real footage so far is one downloaded FPV
  forest clip with no ground truth ([Real FPV footage](#real-fpv-footage-a-banking-camera-test)).
  Numbers on real orchard footage would differ.
  Isaac Lab / Isaac Sim needs at least an RTX 3070 and 32 GB of RAM, more than this PC
  has. Next: real orchard video through the ground station ([`ground_station.py --link
  video`](scripts/ground_station.py)) for the sim-to-real gap, then a Tello.
* No global pose-graph optimisation or loop closure. On the largest orchards (0.9-1.6 km of
  flight) drift near the edges can exceed half a row spacing and add or drop an edge row;
  re-seen rows are the natural loop-closure constraint. The raw trunk map also keeps
  duplicates, which the structure-based size estimate mostly ignores.
* In wide alleys (5 m and more) the measured row spacing can come out 7-11 % short, which
  adds a row. Close-range depth or a learned depth correction for trunks is the fix to try.
* Better exploration alone does not fix row counts: `explorer-v2` (above) removes the early
  stop and the livelock but counts rows no better with the camera.
* Metric scale relies on locally flat ground and a known flight height (the realistic
  world tests gentle hills); the size estimate assumes straight, parallel rows (true of
  planted orchards, not of irregular groves).
* In the realistic world, monocular depth misses many low branches and small bushes (see
  above); a real drone should carry a forward rangefinder or a depth sensor for obstacles.
* Exploration is classical (frontiers). Natural next steps: a learned exploration policy
  compared against this baseline, and an adversarial "environment agent" that varies
  lighting, fog, row irregularity and terrain to find where camera-only navigation breaks.

## License

MIT
