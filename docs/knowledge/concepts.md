# Concepts

How the main techniques work, with the numbers that matter. One `##` section per concept;
the heading's slug is its id in the knowledge graph.

## Ground-plane scale

Depth Anything V2 (metric outdoor) gets the shape right but the scale about 5x too far for a
camera 1 m above grass. Each frame, a RANSAC plane is fitted to the bottom 12 % of the image
(`scale.py`: stride 3, 150 iterations, inlier threshold 3 % of the plane distance, at least
50 % inliers, normal within 25 deg of the expected up). Depth is rescaled so the camera sits
at the known flight height; the scale is the median of the last 5 accepted frames. See
[[known-flight-height-as-the-scale-prior]] and [[narrow-ground-band]]. Used by [[perception]].

## Rising ground

Over open, featureless grass the network bends the ground upwards beyond a few metres.
Points 0.12-0.6 m above the fitted plane and further than 2.5 m are removed from the
odometry feature mask (mapping may still use them to free space). In [[perception]].

## Sky and depth-edge masks

Sky: a colour rule (blue above red and green, bright) in [[masks]]; enough for the simulator,
not for real footage ([[expected-on-real-footage]]). Depth edges: the network smooths a depth
step into a ramp ("flying pixels"); pixels with a max/min ratio above 1.15 in a 5x5 window or
a relative gradient above 0.05 are masked.

## Visual odometry

Shi-Tomasi corners spread over a grid, tracked with pyramidal Lucas-Kanade (constant-velocity
prior, forward-backward check), pose from PnP + RANSAC against the keyframe's 3-D points,
then Levenberg-Marquardt. The ground plane fixes gravity and height every frame, so only x, y
and heading drift. In [[vo]]; evaluated in [[vo-on-a-scripted-flight]].

## Trunk detection

Obstacles come only from compact vertical clusters 0.25-1.45 m above ground and within 5 m,
with the centre moved back by 2r/pi because only the trunk's front half is seen. See
[[obstacles-only-from-trunk-clusters]]. In [[mapping]].

## Occupancy grid

A 2-D grid at flight height. Every visible point frees the line of sight to it (out to 8 m,
where depth is still usable); trunks are the only obstacles. In [[mapping]].

## Row compass

Rows are straight and parallel: straight lines of recently seen trees (RANSAC, at least 3
trees) must keep the orientation frozen from the first mapped trees, modulo 90 deg; heading
errors up to 35 deg are pulled back. In [[mapping]]. Part of
[[structure-based-drift-correction-instead-of-loop-closure]].

## Row lattice

Rows are evenly spaced: row lines seen now must fall on the lattice. The sideways residual,
modulo the measured row spacing, corrects the position across the rows. Fails when drift
exceeds half a row spacing ([[edge-drift-on-long-flights]]). Needs
[[row-spacing-measurement]] first. In [[mapping]].

## Landmark re-sighting

Trunks seen again pull the position back, translation only, with an anisotropic gate (0.6 m
along the rows, 1.2 m across) and gain 0.5. Rotation from a few landmarks random-walked the
heading, so it is not used. In [[mapping]].

## Row spacing measurement

Spacing comes only from trunks seen within 4 m over a short window (about 12 s), where depth is
accurate. Until enough of these samples exist, nothing uses a spacing at all, and the explorer
turns full circles to collect them. Single-frame estimates were 8-16 % short in wide alleys.
See [[short-row-spacing-in-wide-alleys]] and [[held-out-round-1-failures]]. In [[mapping]] and
[[size_estimation]].

## Size estimation

Grid orientation from tree lines; the row axis is the one with the smaller in-line spacing
(revisited until clear); rows are density peaks of the trees' cross-row coordinate; length
from runs of at least 3 trees per row; width = (rows - 1) x spacing. In [[size_estimation]].

## Frontier exploration

A 360-deg look-around, then nearest-frontier exploration on a 0.4 m planning grid (Dijkstra,
inflated obstacles, unknown space passable at a cost, cells far from trees cost 2.5x more). A
frontier counts only within max(5 m, 1.5 row spacings) of a mapped tree, so open field stops
attracting the drone; until the spacing is measured, frontiers within 12 m of the start count
too. When none counts, the drone looks around once more and stops. In [[explore]]; the revised
version is in [[explorer-v2-comparison]].

## Safety layer and stall watchdog

The safety layer backs away from or stops short of any trunk seen at least twice. The watchdog
(commit 4bc91dc) ends a run as "stuck" after 150 s (1500 steps) within 1.5 m of one spot. See
[[livelock-beside-a-trunk]]. In [[explore]] and [[agent]].

## Realistic world

`--world realistic` adds, on the classic trunk positions and from a second random stream:
terrain (hillside 0-3 deg, rolling relief 0.2-1.0 m, 2-5 m bumps; analytic height plus a
MuJoCo height field and a matching tilted outer plane), three tree size classes, bushes
(tree lines, alleys, headlands), grass tufts, and low branches with leaf clusters hanging to
0.85-1.3 m. `RealismConfig` adds rangefinder altitude hold over the terrain, wind (residual
drift, lean), yaw disturbance, one step of command latency, 2 % dropped frames,
auto-exposure, motion blur, vignetting, sensor noise, and random sun or overcast sky. The
classic world is byte-identical to `main` (layouts, scene XML, dynamics; frames differ by GPU
noise only). Not modelled: rolling shutter, lens distortion, moving leaves, rain, battery
sag. In [[orchard]], [[terrain]], [[sim]]. Rendering pitfall: [[shadow-acne-on-the-height-field]].

## Tree size classes

Classes by trunk diameter: small < 14 cm <= medium < 24 cm <= large ([[trees]]). A planted
orchard has a main class, sometimes a second block of another class, young replants (8 %)
and old survivors (4 %). The agent measures diameters ([[trunk-diameter-from-the-image]]),
keeps up to 60 samples per landmark within 4 m, and classifies the median of at least 3.

## Trunk diameter from the image

Depth finds the trunk; the image gives its silhouette. In 9 rows between 0.35 and 1.25 m, the
run of pixels at the axis depth is snapped to the strongest intensity edges (sub-pixel), the
edge rays give the subtended angle, and r = rho_s s / (1 - s) with rho_s the front-surface
range. Error follows depth's relative error. See [[trunk-perception-evaluation]]. In
[[trunk_vision]].

## Information form trunk fusion

Detections are precise across the viewing ray (3-5 mm) and poor along it (0.1-0.2 m, biased),
so each gets an anisotropic covariance (along: 0.05 + 0.06 r m, across: 0.02 + 0.02 r m, the
latter covering about 1 deg of heading error) and landmarks are fused as Lambda = sum
Lambda_i, eta = sum Lambda_i z_i. Views from different directions triangulate instead of
averaging biased ranges (two views 90 deg apart, 0.25 m bias: 3 cm error vs 16 cm). Drift
correction weights matches the same way; from a single viewpoint this halves, not removes,
the range bias read as pose error (a bounded offset). Not the default: in flight it was no
better than the range-weighted mean ([[range-weighted-mean-trunk-fusion-by-default]]). In
[[mapping]].

## Hazard grid

Non-trunk obstacles (bushes, low branches, leaves) in a separate log-odds grid: only points
0.55-1.45 m above the ground plane (the height the drone sweeps) and within 4 m. Hits need 3
points in a 0.2 m cell; each pixel ray clears only the cells where it passes at band height,
so ground rays under a branch do not erase it; sky rays clear to 4 m. A cell is a hazard
above log-odds 1.5 (two frames of hits). Points within 0.35 m of a trunk detection are left
to the trunk map. The explorer draws hazards into every planning grid and stops or backs away
within 0.38 m. Revises [[obstacles-only-from-trunk-clusters]]. In [[hazards]], [[explore]].

## Overcast sky mask

The colour sky rule misses grey skies completely. Added: bright (V > 140), unsaturated
(S < 50), untextured (7x7 std < 6) regions that touch the top or upper sides of the image or
lie wholly above the horizon row from the camera pitch, grown 4 px into adjacent bright grey
pixels. Missed sky: 0.7 % classic, 0.4 % clear, 0.5 % overcast. In [[masks]],
[[perception]].

## GPU thermal guard

Keeps the GPU below 70 C: duty-cycle throttle from 64 C (sleep work x (1/f - 1), f falling
to 0.2), pause at 68 C until 60 C. NVML via ctypes, nvidia-smi fallback; refuses to run if it
cannot read the temperature. Used by `run_explore.py` and `eval_trunks.py`. With fp32 depth a
single evaluation reached 68 C and paused 11 times; with fp16 it stayed at 56 C. In
[[thermal]].

## Bump detection

When the explorer has commanded at least 0.4 m/s forward for 0.5 s and the odometry moved
less than a quarter of that, the drone is pressing against something the camera did not map
(or placed too far). A hazard goes 0.4 m ahead, the drone backs off for 0.8 s and replans.
No new sensor. In [[explore]]; results in [[realism-v3]]; see [[low-branch-contacts]].
