# Follow-Bench 2.0 integration in Isaac Sim (design)

Status: **design only, no code yet** (2026-12-01). The first implementation step is the host probe (Step 0, §7).

Scope: port the pedestrian scenes and crowd behaviour of Follow-Bench 2.0 (FB2, CARLA, MIT licence) into Isaac Sim 6.2
for person-following experiments with a Unitree Go2 and a low RGB-D camera. Everything lives in `fb2_isaac/`. The
HuNavSim wrapper in `src/` is **not modified** and is not needed at run time (no ROS 2, no HuNavSim services). Modules
of `src/hunav_isaac_wrapper/` may be reused later as building blocks (§5); that is decided after Step 0.

## 1. Decisions (2026-12-01)

1. Base: Isaac Sim 6.2 (pip install), headless, single GPU
   (`SimulationApp({'headless': True, 'multi_gpu': False, 'active_gpu': 0})`).
2. Scenes: FB2's 2D layouts (`assets/scenes/<scene>/gridmap_roi.npz`, polygons, flow points, routes) are rebuilt
   procedurally in USD. `corner` first. The builder has an `--env indoor|outdoor` switch (same 2D layout and crowd
   logic; only walls / ceiling / lights / ground / props differ); **indoor first**.
3. Crowd: FB2's own SFM (`followbench/sim/pedestrian_sfm.py`) + gridmap A* + per-scene state machines decide where each
   pedestrian goes. IRA / NavMesh routing is not used for decisions. How the characters are animated is decided in
   Step 0 (§5.1).
4. Robot: **the Go2 uses physics from the start** (articulated Go2 + a locomotion policy). Pedestrians are
   non-physics; robot-person / robot-obstacle collisions are checked geometrically.
5. Timing: camera rendered and exported at **30 Hz**; the FB2 crowd logic runs at **10 Hz** (a new decision every 3rd
   frame; characters keep moving between decisions).
6. Coordinates: right-handed, Z-up, metres everywhere. FB2 data (CARLA, left-handed) is converted once at load time
   (§4.1).
7. FB2 scene data is not copied into this repo; it is read from an FB2 checkout via `--fb2-assets-dir`.
8. Ported numbers are not comparable to published FB2 (CARLA) numbers; every baseline is re-run in the port.

## 2. Data flow

```
FB2 scene data ──► scene builder ──► Isaac Sim scene (USD, indoor | outdoor)
                                          │
FB2 crowd logic (SFM + A*, 10 Hz) ──► WalkerBackend ──► animated characters
          ▲                                │
          └──── actual character poses ────┤
                                          │
  RobotBackend (physics Go2 + RGB-D camera) ──► RGB / depth / instance masks / poses (30 Hz)
                                          │
              exporter ──► TUM-format RGB-D sequence + eval_gt/ (masks, skeletons, per-person poses)
                                          │
              downstream perception / follower (outside this repo); later closed loop:
              follower ──► (vx, vy, wz) ──► RobotBackend
```

## 3. Layers and sources

| Layer | Content | Source |
|---|---|---|
| Scene data | `gridmap_roi.npz`, ROI polygon, flow points, routes | FB2 as-is (external) |
| Scene builder | gridmap obstacles -> walls (indoor 3.5 m, ceiling, lights) or facades + sky (outdoor); optional prop sublayer | new |
| Crowd behaviour | `pedestrian_sfm.py` | FB2 as-is |
| | scene `npc_runtime.py` (A*, paired flows, target round trip); only the CARLA actor calls are replaced | FB2 adapted |
| Characters | WalkerBackend: spawn, drive per decision tick, read back actual pose + skeleton | new (method from Step 0) |
| Robot | RobotBackend: articulated Go2 + policy, camera mount, sensors | new (may reuse §5.2) |
| Collision | geometric (robot / person circles, gridmap clearance) | new |
| Episode control | one shared EpisodeTerminator (FB2 duplicates it per scene) | new |
| Logging / metrics | `followbench/evaluation/logging.py`, `metrics.py` | FB2 as-is |
| Export | TUM sequence + `eval_gt/` | new |
| Static map | empty-scene depth sweep -> point cloud; empty-scene sequence for mapping; direct static render | new |
| Baselines (later) | FB2 planners / perception, run from an external checkout | FB2 as-is + thin adapter |

Dropped from FB2: CARLA world / server, Scout robot, weather, vehicles, G1 humanoid, teleop, CARLA tools.

## 4. Contracts

### 4.1 Frames
- World: right-handed, Z-up, floor at z = 0.
- FB2 -> world: `x = x_c - x0`, `y = -(y_c - y0)`, `yaw = -yaw_c` (per-scene origin `(x0, y0)`; corner: `(76.0, 45.0)`).
  The SFM may run directly in world coordinates (the reflection keeps distances; only the signed passing preference
  flips, consistently for all agents); gridmap lookups use the inverse transform.
- Camera: USD camera (-Z forward, +Y up) -> OpenCV optical frame (+z forward, +y down):
  `R_w_cv = R_w_usd @ diag(1, -1, -1)`.

### 4.2 Timing
- Render / export 30 Hz. Crowd decisions 10 Hz (every 3rd frame).
- Go2 physics at the policy's own rate, 200 Hz (policy 50 Hz). Default cadence: physics steps per rendered frame in
  the repeating pattern [7, 7, 6], i.e. frames at 0.035 / 0.070 / 0.100 s: exactly 20 physics steps, 5 policy steps
  and 3 frames per 0.1 s crowd tick (30.000 Hz on average, 33.3 +- 3.3 ms). 240 Hz physics (8 steps per frame) is
  only a comparison in Step 0 P8.
- `rgb.txt` / `depth.txt` carry the TRUE render time of each frame; consumers that use the row index see <= 1.7 ms
  jitter.

### 4.3 Camera (default, configurable)
- 640 x 480, pinhole fx 608.4176, fy 608.2731, cx 324.5126, cy 250.7906 (RealSense D435i), no distortion.
- Mount on the Go2 body: x +0.23 m, height 0.43 m above the floor, pitch 9.67 deg up, roll 0 (roll is a config value).
- Depth = `distance_to_image_plane` (metres along the optical axis).

### 4.4 Export layout (per sequence)
```
rgb/<row:06d>.png      depth/<row:06d>.png (uint16 mm)      rgb.txt  depth.txt  frames.txt
groundtruth.txt        camera-to-world, "t tx ty tz qx qy qz qw", OpenCV optical frame
config.yaml            intrinsics, depth_scale 1000, cam_height_m 0.43, floor_z_m 0.0
eval_gt/               evaluation only, never an input of the perception under test:
  semantic_ids/id<K>/<row>.png   per-person binary masks (instance segmentation)
  owner.json                     target person id and character asset
  persons_gt.csv                 row, t, id, x, y, z, yaw, vx, vy, visible pixels
  skeleton_gt/<row>.json         per-person joint world positions + root pose
```
A frame is identified by its `rgb.txt` row. Consumers must not assume a floor height: it is written in config.yaml.

### 4.5 Target pinning
The target (followed person) uses a fixed character asset given by `--target-character`; distractors are sampled
from the pool without it (FB2 samples the target at random every episode). Look-alike distractors only on request.

## 5. Backends

### 5.1 WalkerBackend (method decided in Step 0)
Interface: `spawn(id, asset, x, y, yaw)`, `drive(id, x, y, vx, vy)` once per decision tick, `pose(id)` -> actual
`(x, y, z, yaw, vx, vy)`, `skeleton(id)` -> joint world positions, `teleport(id, ...)` (spawn / reset only),
`destroy(id)`.
Candidates compared in Step 0 P2:
- (a) motion matching (`omni.anim.behavior.core`): `move_to(position + v * lookahead)`, navmesh required, poses read
  from the agent (Fabric). The crowd logic then uses the ACTUAL pose of each character as its state.
  `src/hunav_isaac_wrapper/behavior_agent.py` implements this pattern for 6.0 (reusable after Step 0).
- (b) per-tick root placement + an AnimationGraph walk / idle blend. Known risk on 6.x: per-tick teleports render as
  idle (no gait); the 4.x retarget path produced a static clip on 6.0.

### 5.2 RobotBackend
Interface: `reset(x, y, yaw)`, `step(vx, vy, wz)` (body frame, clamped to the policy's command range), `state()`,
`sensors()` -> rgb, depth, instance ids + id map, camera pose (OpenCV), K.
Go2: articulated `Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd` + a flat-terrain locomotion policy. Step 0 P8 checks
whether the policy shipped with Isaac Sim 6.2 walks. If not, candidates: the policy and explicit-actuator driver in
`src/config/policies/go2/` + `src/hunav_isaac_wrapper/robots/` (tested on 6.0), or a new Isaac Lab training.
Floor and walls need colliders for the Go2; pedestrians have none.

### 5.3 CollisionBackend
Split by obstacle class (one event schema, FB2's `collision_events.jsonl`):
- robot-person / robot-target: geometric, `d < r_robot + r_person + margin` (0.35 m / 0.30 m) between the Go2's
  physics base pose and each character's actual pose (characters have no colliders);
- robot-wall / robot-prop: PhysX contact reports on any Go2 link against static wall / prop prims (exact body shape);
  the gridmap clearance check is logged as a secondary signal (and is the fallback for a non-physics robot);
- robot-floor: ignored (foot contacts), except a `robot_fell` telemetry flag for body-floor contact.

### 5.4 EpisodeTerminator
FB2 priority order: route done (success) -> target / pedestrian / obstacle collision -> target too far
(> 3.0 m for 10 s) -> optional monitors (identity lost, stuck; logged only) -> max active time.

## 6. Layout

```
fb2_isaac/
  DESIGN.md                this file
  THIRD_PARTY_LICENSES/    FB2 MIT notice (when FB2 code is adapted)
  configs/                 corner.yaml, camera.yaml, probe.yaml
  core/                    frames.py, interfaces.py, terminator.py, exporter.py, static_map.py
  backends/                isaac_world.py, walker_*.py, robot_go2.py, collision_geometric.py
  scenes/                  corner_builder.py (--env indoor|outdoor), corner_crowd.py
  scripts/                 probe_step0.py, capture_enroll.py, run_episode.py
  tests/                   CPU-only unit tests (frames, terminator, exporter)
```

## 7. Steps (each with its own pass / fail check before the next)

- **Step 0, host probe** (bare stage: one Mesh floor, one wall, one camera, 1-20 characters; no FB2 code):
  - P1 character pool in 6.2 (adult characters, motion-library retarget tags, Looks colour override);
  - P2 character drive (a) vs (b) on scripted inputs driven at the 10 Hz crowd cadence (straight 0.5 / 1.0 / 1.5 m/s,
    90 deg turn, stop-go, 180 deg in-place turn; look-ahead 0.3 / 0.5 / 0.8 s for (a)). Gates, all computed by the
    probe: knee flexion range >= 35 deg at 1.0 m/s; stance-foot horizontal speed median <= 0.15 m/s (fail > 0.30);
    XY tracking error mean <= 0.30 m, max <= 0.50 m, 0 wall penetrations; achieved speed monotonic and 1.0 m/s within
    +-25 %, stop settles < 0.10 m/s within 1.0 s without orbiting. 180 deg turn: max torso yaw rate and min knee
    distance reported (no gate; videos for a human check). Rule: only (a) passes -> (a); both -> lower foot sliding;
    neither -> stop and review. (b) is time-boxed: if the first 1.0 m/s test shows bind pose / no gait, record and stop;
  - P3 ground truth: per-frame pose + joint world positions, joint names, projection check against instance masks;
  - P4 camera: projection vs §4.3 (< 0.1 px, principal point via aperture offsets), depth annotator, instance ids,
    mount at x 0.23 m on the Go2 base (no self-occlusion), pitch / roll of the optical axis; a known 3D marker
    back-projected from (u, v, depth) must come back within 1 cm; a short sequence in the §4.4 layout;
  - P5 wall time per 30 Hz frame with 1 / 10 / 20 characters + 3 annotators + the physics Go2;
  - P6 enrollment motion: static A-pose with a root turn, else a slow small circle;
  - P7 navmesh bake for the P2 stage only (Mesh only, settings in cm), bake time;
  - P8 physics Go2: does the 6.2 policy walk at 200 Hz with the [7, 7, 6] cadence (straight 0.3 / 0.5 / 0.8 m/s,
    yaw +-0.6 rad/s, strafe +-0.3 m/s, sudden stop 0.8 -> 0: velocity tracking, base height, camera bob / pitch /
    roll, stop distance / time); 240 Hz comparison (< 5 % difference = equivalent); Go2-wall PhysX contacts
    readable with floor contacts filtered out.
  - P1 also checks that the asset root resolves the Go2, environment and character paths used later.
- Step 1: enrollment capture of one character (from P6) for the downstream avatar check.
- Step 2: `corner` indoor build + static maps; check: zero intrusion into the ROI, flow anchors aligned < 1 cm.
- Step 3: WalkerBackend + corner crowd (10 / 20 walkers, 60 s, deterministic seeds, no wall penetration).
- Step 4: RobotBackend (physics Go2), collision, terminator, exporter; check: exported sequences load downstream,
  FB2 `metrics.py` runs on the logs.
- Step 5: open-loop export of corner episodes for the downstream pipeline; then the prop sublayer (pillars, tables,
  chairs, door) for occlusion / contact scenarios.
- Step 6: closed loop (follower in the loop) + FB2 baselines. Step 7: outdoor variant, `passage` / `plaza` / `park`.

## 8. Licences
- FB2 code and scene data: MIT (keep the notice in `THIRD_PARTY_LICENSES/` when code is adapted).
- This repo: MIT (`src/package.xml`).
- NVIDIA USD assets (characters, environments, Go2): NVIDIA Isaac Sim Additional Software and Materials License:
  never commit `.usd` assets; load them from the asset root at run time.
- FB2 third-party baselines (OA-VAT and TrackVLA without licence, KPR Hippocratic 3.0, YOLO AGPL, ...): never vendored;
  run from an external checkout.

## 9. Open questions
1. WalkerBackend method (Step 0 P2) and the pass / fail rule between (a) and (b).
2. Go2 policy (Step 0 P8); the rate alignment default is fixed (§4.2).
