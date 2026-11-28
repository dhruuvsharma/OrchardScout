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

## Farm world

The most detailed world (`--world farm`, [[farm]], [[treegen]], [[scene]]), on the classic
layout of the same seed. Gentle terrain ([[terrain]] `FarmTerrain`: 0-1.5 deg, 5-30 cm
relief sampled every 10 cm, row berms 4-12 cm, wheel ruts 2-6 cm, a drainage ditch in 40 %
of orchards); soil strips with ragged edges, a gravel track. Procedural trees: trunk with
root flare and taper (nominal radius at 0.8 m), 3-6 scaffold branches with secondaries,
crowns of 8-260 lumpy leaf clusters with gaps; crown form per planting block (central
leader, globe, open vase), season per orchard (summer, autumn, bare winter trees with
twigs), fruit in half the orchards, low branches in 10 % of trees; size classes as in the
[[realistic-world]]. Undergrowth (bushes, weed blades, tufts), rocks, pruning debris.
Structures: boundary on 1-3 sides (stone wall, wooden fence, wire fence, hedge) with a gate,
shed with tank, fruit bins, tractor, trellis posts with 3 mm wires (20 % of orchards), drip
lines; hills on the horizon. Every object exists twice: as solids (ellipsoids, tapered
capsules, oriented boxes) for collisions and evaluation, and as render meshes (one per
object part and class) added with `MjSpec`. Rendered leaf clusters are jittered inwards
only, so the visible surface lies inside its solid. `OrchardSim.segmentation()` gives the
class of every pixel (sky, ground, trunk, branch, foliage, undergrowth, structure, rock);
it needs its own renderer without multisampling ([[segmentation-ids-blended-by-multisampling]]).
Rendering costs ~3 ms per frame (camera effects ~20 ms).

## Voxel map

The 3-D map ([[voxels]]): a probabilistic occupancy map in log-odds (OctoMap-style) at
10 cm, in blocks of 8^3 voxels allocated on first hit, with mean colour and class votes per
voxel. Hits: depth points within 7 m, one update per voxel per frame, weighted down from
1 at 3 m to 0.3 at 7 m (monocular depth error grows with range). Free space, projective (as
in nvblox / supereight): every voxel ever hit that lies in the frustum is projected and
compared with the minimum depth over the pixels it covers (a min-pyramid picks the level
matching its footprint); it is cleared only if all of them see beyond it by max(0.2 m, 8 %
of the depth). A thin pole survives views through the gaps around it (test). Occupied:
log-odds >= 1.2 after >= 2 frames with a hit (one frame's depth is never enough). The map
frame is the agent's: z is height above the local ground, because the odometry holds the
camera at the flight height ([[visual-odometry]]). Integration ~25 ms per frame. Outputs
([[export3d]]): an HTML viewer of cubes coloured by height (or camera colour, or class),
GLB and PLY cube meshes, a still render. Scored with [[3-d-map-scores]].

## 3-D map scores

[[eval3d]]: precision@d = share of map voxels within d of a true surface (any true surface,
seen or not); recall@d = share of the true surface voxels the camera saw (ground-truth
depth along the true trajectory, same 7 m range) with a map voxel within d; F-score; per
class. Frame convention: world x, y and height above the terrain, matching the agent's
terrain-following map; on slopes this alone puts distant ground up to ~0.2 m off (1.5 deg
at 7 m), so ground precision is a little pessimistic. Farm world only (truth sampled from
the render meshes at 4 cm).

## Image filters

[[filters]], all without extra networks, at half resolution (~35 ms per frame): image
quality (variance of the Laplacian, exposure), CLAHE, vegetation indices ExG and
ExGR = ExG - ExR (Meyer and Neto 2008), surface normals from depth, height above the ground
per pixel, vertical-edge strength, DIS optical flow with divergence (looming), and
motion-parallax depth (flow + odometry motion, midpoint triangulation, only where the
parallax angle is >= 1 deg). A rule-based labeller combines them: sky; ground (low and
flat); trunk (vertical, not green, 0.15-1.6 m); foliage / undergrowth (green above / below
1.45 m); branch (not green, above 1.45 m); rock (low, not flat); structure (the rest). The
labels give the voxels their class. Measured in [[filter-evaluation]].

## Drone link

[[transport]], [[sim_drone]], [[ground]], [[tello]]: the drone streams its camera and telemetry over UDP to a ground station that runs
every model and sends body-frame velocity commands back ([[offboard-compute-over-a-udp-link]]).
Video: H.264 (x264 ultrafast, zerolatency, no B-frames, key frame every 10 frames, 1.2
Mbit/s since 691f7b7, 2.5 before; PyAV) or JPEG, split into 1400-byte datagrams with a 24-byte
header (frame number, capture time, fragment); a frame with a lost fragment is dropped, and
in lockstep the drone resends a frame left unanswered for 1 s (up to 5 times) and sends a key
frame when the ground asks for one. Telemetry (rangefinder
height, IMU attitude, battery) and commands are JSON datagrams; each command carries the
frame it was computed from. Emulated Wi-Fi on the sending side: 30 +- 10 ms, 1 % loss in
bursts, 8 Mbit/s (`--wifi`). Modes: lockstep (the simulation waits for each command: any
model size, as `run_explore`) and realtime (wall clock, optional slow-down; hover after
0.5 s without a command, stop after 10 s of silence). Sources: the simulated drone
([[script:sim_drone]]), a Tello over its SDK (written to the documentation, untested), a
video file. [[script:ground_station]] runs depth, odometry, the 2-D maps, the voxel map,
the filters and the explorer; [[script:run_networked]] launches both and scores the flight.

## Flight recorder and dashboard video

[[record]], [[script:make_update_video]]: `ground_station.py --record DIR` writes, for every
processed frame, the received image, the metric depth (uint16 mm), a mosaic of eight filter
images (classes, ExG, normals, height above ground, optical flow, vertical edges, parallax
depth, CLAHE), the 2-D map panel and one JSON line of numbers (pose, depth scale, features,
per-module times, link counters, estimate, tree classes, GPU temperature), plus a 3-D map
snapshot every 10 frames. Nothing feeds back into the flight. The video script composes a
1920x1080 dashboard from it offline (so the layout can change without flying again), adds
the drone log's running link totals and, marked as truth, the position error and the true
orchard size, and renders the 3-D view with `export3d.render_view` (perspective, painter's
algorithm over exposed cube faces, fog; ~0.1 s per view on the CPU).


## Attitude from trunk lines

[[attitude]], used by [[video_file]] (`ground_station.py --link video --level roll`): roll
and pitch of a banking camera from the images alone. Trunks are vertical, so their image
lines (LSD segments) meet at the vertical vanishing point, which is world 'up' in the camera
frame: each segment and the camera centre span a plane with normal n, and up satisfies
n . u = 0 for every trunk segment (RANSAC over pairs near the predicted up, then a weighted
least-squares refinement; the result does not depend on the focal length for roll, only
for pitch). Between frames, the rotation from KLT corners and the essential matrix predicts
the next up (a gyro substitute, rejected above 25 degrees per frame); a complementary
filter pulls the prediction towards the trunk measurement with a gain that grows with the
inlier line length; measurements more than 20 degrees off are ignored unless 8 in a row
agree; no upside-down solutions (no flips). Levelling rotates the image about the principal
point by the roll: an exact virtual rotation of the camera, so depth, odometry and maps see
a level camera; pixels outside the rotated frame are passed as `invalid` and get no depth,
no features and no map updates ([[perception]], [[agent]]). Pitch is kept: the per-frame
ground plane already handles it (`--level full` also sets the pitch). Burned-in captions
or OSD text: `--mask x0,y0,x1,y1,t0,t1` fills them in and marks them invalid.
