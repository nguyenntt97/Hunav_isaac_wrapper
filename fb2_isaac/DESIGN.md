# Follow-Bench 2.0 integration in Isaac Sim (design)

Status: **Step 0 (host probe) done** (2026-12-01; probe scripts in `scripts/probe_step0/`, status per probe in §7).
The decisions taken from Step 0 are written into §4.4, §5.1, §5.2 and §5.3; the next step is Step 1 (§7).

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
  RobotBackend (physics Go2 + RGB-D camera) ──► RGB / depth / per-person masks / poses (30 Hz)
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
- Stepping (verified in Step 0 P5): per frame, n x `world.step(render=False)` (physics + policy callback), then
  `world.render()` with the Kit loop step size set to n x physics_dt (`omni.kit.loop` `set_manual_step_size`). The
  timeline, and with it the behavior.core characters, then advances by exactly the true frame time (35 / 35 / 30 ms).
  Do NOT use the pattern rendering_dt = physics_dt with a final `world.step(render=True)`: the timeline then advances
  only 5 ms per rendered frame and the characters walk at 1/6.7 of their commanded speed (P5 diagnostic: 0.165).
- Annotator latency (P5): the data read from the annotators right after `world.render()` matches the character and
  camera poses of the PREVIOUS frame better than the current ones (joints projected into the per-person mask:
  1.00 vs 0.92 at N = 1). The exporter must pair each image with the poses it was rendered from (Step 4 check).

### 4.3 Camera (default, configurable)
- 640 x 480, pinhole fx 608.4176, fy 608.2731, cx 324.5126, cy 250.7906 (RealSense D435i), no distortion.
- Mount on the Go2 body: x +0.23 m, height 0.43 m above the floor WHILE WALKING (the standing height follows from the
  policy's base height), pitch 9.67 deg up relative to the base, roll 0 (roll is a config value).
- Depth = `distance_to_image_plane` (metres along the optical axis).

### 4.4 Export layout (per sequence)
```
rgb/<row:06d>.png      depth/<row:06d>.png (uint16 mm)      rgb.txt  depth.txt  frames.txt
groundtruth.txt        camera-to-world, "t tx ty tz qx qy qz qw", OpenCV optical frame
config.yaml            intrinsics, depth_scale 1000, cam_height_m 0.43, floor_z_m 0.0
eval_gt/               evaluation only, never an input of the perception under test:
  semantic_ids/id<K>/<row>.png   per-person binary masks (semantic_segmentation, class person_<K>)
  owner.json                     target person id and character asset
  persons_gt.csv                 row, t, id, x, y, z, yaw, vx, vy, visible pixels
  skeleton_gt/<row>.json         per-person joint world positions + root pose
```
A frame is identified by its `rgb.txt` row. Consumers must not assume a floor height: it is written in config.yaml.

Masks: every character gets its own semantic class `person_<K>` (Replicator `class` label on the character root
prim) and the masks come from the `semantic_segmentation` annotator (`colorize=False`), split per class.
`instance_segmentation` is NOT used: in Isaac Sim 6.2 it froze at the first frame on characters whose pose is driven
through Fabric (omni.anim.behavior.core), while rgb / depth / semantic_segmentation updated every frame (Step 0 P3).
Non-person classes (walls, props) may get their own semantic labels later; persons stay `person_<K>`.

### 4.5 Target pinning
The target (followed person) uses a fixed character asset given by `--target-character`; distractors are sampled
from the pool without it (FB2 samples the target at random every episode). Look-alike distractors only on request.

## 5. Backends

### 5.1 WalkerBackend (decided in Step 0: method (a))
Interface: `spawn(id, asset, x, y, yaw)`, `drive(id, x, y, vx, vy)` once per decision tick, `pose(id)` -> actual
`(x, y, z, yaw, vx, vy)`, `skeleton(id)` -> joint world positions, `teleport(id, ...)` (spawn / reset only),
`destroy(id)`.
Method **(a) motion matching with `omni.anim.behavior.core`** (Step 0 P2; accepted after a visual check of the videos):
- each character is a stock Isaac People character with `ApplyBehaviorAgentAPICommand` (motion library
  `Isaac/People/MotionLibrary/HumanMotionLibrary.usd`, rig `Human`) on a baked navmesh; agent obstacle avoidance and
  auto avoidance are off (the crowd logic decides where people go);
- per decision tick (10 Hz): `set_speed(|v|)` and `move_to(position + v * 0.8 s, False)` (look-ahead 0.8 s; 0.3 s gave
  short stiff strides, 0.5 s showed teleport-like jumps in the video); stop = `idle()`; in-place turn =
  `idle(facing=direction)`;
- the crowd logic always uses the ACTUAL pose read back from the agent (`get_world_translation` /
  `get_world_rotation`), never its own commanded pose;
- joints: `get_joint_world_transform(i, ...)` in skeleton joint order (101 joints, same rig for all adult characters);
  22 SMPL-X body joints are mapped by name (Step 0 P3);
- measured in Step 0: speeds 0.52 / 1.01 / 1.51 m/s for 0.5 / 1.0 / 1.5 m/s commands, XY tracking mean 0.16 m /
  max 0.34 m, stop settles in 0.2 s, knee range 71 deg; stance-foot slip 0.205 m/s at 1.0 m/s (above the 0.15 m/s
  target, accepted).
- Timeline: behavior.core advances with the Kit timeline, i.e. only when the app updates (render step). When the
  robot physics is sub-stepped without rendering, the timeline step of the render update must equal the true frame
  time (see §4.2 and the Step 0 P5 result in §7).
Rejected: (b) per-tick root placement + an AnimationGraph walk (stock 6.2 characters have no AnimationGraph; the
character stayed in bind pose and slid).

### 5.2 RobotBackend
Interface: `reset(x, y, yaw)`, `step(vx, vy, wz)` (body frame, clamped to the policy's command range), `state()`,
`sensors()` -> rgb, depth, per-person masks + id map, camera pose (OpenCV), K.
Isaac Sim 6.2 policy API (extension `isaacsim.robot.policy.examples` 7.x; the 6.0 class `Go2FlatTerrainPolicy` is
removed):
- `PolicyArtifact` (policy file + env config + IO descriptor), `PolicySpec` (artifact + robot asset + timing), and
  `RobotPolicyRunner(spec, prim_path, position, orientation)`: `spawn()`, `restart_from_default_state(cmd)`, then
  `step(dt, cmd)` from a POST_PHYSICS_STEP callback at every physics step (the runner applies its own decimation);
  `get_go2_spec()` gives the shipped Go2 spec;
- actuators: explicit DC motor model (`ArticulationActuators`: PD drive + DC-motor torque clamp, kp 25, kd 0.5,
  effort limit 23.5 N m, velocity limit 30 rad/s), not the implicit PhysX joint drive;
- asset: `Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd` (the asset the policies were trained with);
- physics 200 Hz, policy 50 Hz (decimation 4), [7, 7, 6] physics steps per rendered frame (§4.2); 240 Hz is not
  equivalent (the policy would run at 60 Hz);
- policy: the policy shipped with 6.2 walks forward but crouches (base 0.13-0.15 m while walking), does not turn in
  place and drags its body at 0.3 m/s, so it is not used. Candidate: an external flat-terrain checkpoint wrapped with
  `PolicyArtifact` / `PolicySpec` (`backends/robot_go2.py`); status in §7 (Step 0 G). An own policy trained with
  Isaac Lab 3.0 (`training/`, `policies/go2_flat_yaw/`) exists but failed its evaluation (§7, G2) and is not used;
- camera mount: child prim of the base link, x +0.23 m, pitch 9.67 deg up, roll 0; the local z offset is chosen so
  that the WALKING camera is 0.43 m above the floor (offset = 0.43 m - walking base height). With the external
  flat-terrain checkpoint (walking base 0.3215 m at 0.5 m/s): local z = +0.1085 m, measured camera height 0.437 m
  walking and 0.468 m standing (the base pitches up ~1.7 deg while walking, so the world pitch is ~11.4 deg).
  Re-measure the offset whenever the policy changes.
Floor and walls need colliders for the Go2; pedestrians have none.

### 5.3 CollisionBackend
Split by obstacle class (one event schema, FB2's `collision_events.jsonl`):
- robot-person / robot-target: geometric, `d < r_robot + r_person + margin` (0.35 m / 0.30 m) between the Go2's
  physics base pose and each character's actual pose (characters have no colliders);
- robot-wall / robot-prop: PhysX contact forces on any Go2 link against static wall / prop prims (exact body shape),
  read with `isaacsim.core.prims.RigidPrim("<go2>/.*", track_contact_forces=True,
  contact_filter_prim_paths_expr=[<walls / props>, <floor>])` and `get_contact_force_matrix(dt)` (one column per
  filter prim; a link is in contact when the force norm exceeds a small threshold). Contact report events
  (`subscribe_contact_report_events` / `get_contact_report`) are EMPTY under GPU PhysX in 6.2 and are not used.
  The gridmap clearance check is logged as a secondary signal (and is the fallback for a non-physics robot);
- robot-floor: ignored (foot contacts), except a `robot_fell` telemetry flag for body-floor contact (body links:
  base, head).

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
  training/                Isaac Lab 3.0 task, launcher, pre-training checks and plots (own venv, not used at run time)
  policies/                exported policies (policy.pt + env.yaml + README, small files)
  scenes/                  corner_builder.py (--env indoor|outdoor), corner_crowd.py
  scripts/                 probe_step0.py, capture_enroll.py, run_episode.py
  tests/                   CPU-only unit tests (frames, terminator, exporter)
```

## 7. Steps (each with its own pass / fail check before the next)

- **Step 0, host probe** (bare stage: one Mesh floor, one wall, one camera, 1-20 characters; no FB2 code). Scripts in
  `scripts/probe_step0/`, configs `configs/probe_step0_{a,b,c,g}.yaml`. Status 2026-12-01:
  - P1 character pool: PASS. 21 adult characters, all with the same 101-joint rig and motion-library retarget tags;
    Looks colour override works; Go2, environment, character and motion-library paths resolve. The `original_*`
    folders hold their USD without the `original_` prefix and render almost untextured (white / grey).
  - P2 character drive: (a) behavior.core chosen (look-ahead 0.8 s; G1, G3, G4 pass, G2 foot slip 0.205 > 0.15 m/s
    accepted after a visual check); (b) stopped at the time-box (bind pose).
  - P3 ground truth: PASS. 22 / 22 SMPL-X joints mapped, 99.0 % of projected joints inside the person mask;
    instance_segmentation froze on Fabric-driven characters -> per-person semantic_segmentation (§4.4).
  - P4 camera: PASS. Projection error 0.057 px, 3D marker back-projection 0.1-0.2 cm, tilt 9.67 deg exact, no Go2
    self-occlusion.
  - P5 speed (shipped Go2 policy, [7, 7, 6], 4 annotators): mean wall time per rendered frame 55.3 / 59.7 / 64.3 ms
    for N = 1 / 10 / 20 characters (p95 59.4 / 63.7 / 68.8 ms), i.e. 0.52-0.60 x real time at 30 Hz; render is
    ~2/3 of it (37-42 ms), physics + policy 17-19 ms, skeleton GT 1.8 ms (101 joints) / 0.4 ms (22 joints) at
    N = 20, crowd commands < 0.5 ms, semantic_segmentation +5 ms at N = 20; peak GPU memory 4.1-5.4 GiB; GPU 0
    utilisation ~10 % (CPU / sync bound). Character jump check: behavior.core advances at the commanded speed
    (mid-lane ratio 0.99-1.01) with the stepping of §4.2; single-frame root jumps > 10 cm occur in 0.3-0.6 % of the
    character-frames at N = 10 / 20 (max 0.28 m), almost all at the lane-end turns (whole-body snap: root and pelvis
    together); no yaw jump > 30 deg. To keep in mind for Step 3 (turn handling) and for evaluation (jump frames
    can be listed from the exported poses).
  - P6 enrollment motion: PASS, option (i) static A-pose (arms ~40 deg) with a 360 deg root turn, whole body in
    view on 100 % of the frames.
  - P7 navmesh bake: PASS (12.1 s for the P2 stage).
  - P8 physics Go2, shipped 6.2 policy: walks forward / strafes, but crouches (base 0.13-0.15 m), does not turn in
    place and drags its body at 0.3 m/s -> not used. 240 Hz is not equivalent to 200 Hz (policy rate changes).
    Go2-wall contacts readable via RigidPrim contact forces (§5.3).
  - G (P8 re-run with the external flat-terrain checkpoint, `backends/robot_go2.py`): 4 / 5 pre-declared checks pass
    (no falls, 0 body-floor contacts at 0.3 m/s, walking base 0.31-0.34 m, walk + turn 0.5 m/s / 0.4 rad/s tracked
    96 % / 104 %); in-place yaw FAILS (+-0.6 rad/s with zero linear velocity: the feet stay planted, the body twists
    26-32 deg and stops). Next decision: train an own policy with in-place yaw, or accept the checkpoint with a
    minimum creep speed during turns.
  - **G2 (own policy with in-place yaw, Isaac Lab 3.0.0, 2026-12-02): FAIL, 3 / 5 pre-declared checks** (config
    `configs/probe_g2.yaml`, same 10 trials as G; check 1 = yaw >= 70 % of +-0.6 rad/s, |dyaw| >= 90 deg, four-feet-contact
    fraction < 95 %, no fall, no body-floor contact). Task: `Isaac-Velocity-Flat-UnitreeGo2` (3.0 name of
    `Isaac-Velocity-Flat-Unitree-Go2-v0`) with two changes: `feet_air_time` also active for |wz| > 0.1, and 20 % of the
    environments with pure in-place yaw commands; PhysX backend, actuators of the external checkpoint (explicit DC motor,
    kp 25, kd 0.5, effort 23.5, velocity 30); 4096 environments, 1500 iterations, seed 42, 10 min on GPU 0. Training
    converged (mean reward 35.8, 99 % of the episodes reach the time limit), but in P8:
    - check 1 FAIL: `yaw_pos_0p6` falls at t = 2.2 s (rolls over); `yaw_neg_0p6` turns 171 deg at 80 % of the command;
    - check 4 FAIL (the same fall); checks 2, 3 (base 0.354-0.400 m), 5 (vx 81 %, wz 91 %) pass, but `walk_turn` stumbles at
      t = 2.5 s (base 0.268 m, pitch -17 deg);
    - gait: the feet drag (swing times 5-35 ms for three legs, the RL foot is off the floor ~75 % of the time), tracking
      84 % at 0.5 m/s (external checkpoint: 98 %), camera pitch std 1.6 deg at 0.5 m/s (external: 0.4 deg).
    Nothing was tuned or retrained after the failure. Untested candidate causes: the Isaac Lab 3.0 default rewards differ
    from the ones of the external checkpoint (`base_height_l2` -30 with target 0.40 m is new, `action_rate_l2` is halved);
    `feet_air_time` is (air time - 0.5 s) per touchdown and therefore a penalty for every swing shorter than 0.5 s; the P8
    floor and robot materials average their friction (0.9 / 0.8) while training multiplies it (0.8 / 0.6).
  - **G3 (flat-terrain Go2 with HuNav-aligned config, capped `feet_air_time`, and swing-gated hip abduction yaw term,
    2026-12-02): G3a FAIL 3 / 7, G3b FAIL 5 / 7** (`training/go2_flat_yaw_g3/`, `policies/go2_flat_yaw_g3{a,b}/`,
    `configs/probe_g3{a,b}.yaml`, matched `multiply` floor friction `0.8 / 0.6`, opt-in `--log-joints`). G3a (no hip
    term) collapsed into a crouching shuffle (`0.196 m` min height, `0` lift-offs, `2` falls). G3b (with swing-gated,
    sign-aligned, capped hip abduction yaw reward) eliminated all falls and body-floor contacts across all 10 trials
    under both friction modes (`0 / 0`), restored upright 4-foot trotting (`0.360 m`, `9/9/10/9` lift-offs, camera
    pitch/roll std `0.362° / 0.461°`), and passed every stepping & tracking criterion on `yaw_neg_0p6` (`99.8 %`,
    `-204.0°`, `6/6/6/6` lift-offs); only `yaw_pos_0p6` (`92.9 %`, `+189.7°`, `FL` planted `0/6/6/6`), the Step 1 hip
    ROM gate (`16.5° / 15.2°` vs `21.65°`), and `straight_0p5` hip RMS velocity (`1.120` vs `1.008 rad/s`) remained
    below the 7-check bar.
  - **G4 (off-the-shelf Go2 locomotion policy evaluation & selection, 2026-12-03): `go2_flat_yaw_g3b` SELECTED as the
    simulator's Go2 policy.** Added opt-in per-policy adapters (`backends/policy_adapters.py`, opt-in `policy_adapter`
    kwarg in `backends/robot_go2.py`; default `RobotPolicyRunner` path unchanged), external checkpoint downloader
    (`scripts/download_external_policies.py`), 5 s standing sanity check (`scripts/probe_step0/p8_sanity_stand.py`),
    unit tests (`tests/test_policy_adapters.py`, 7/7 pass), and configs `configs/probe_g4_{isaaclab_flat,isaaclab_rough,himloco}.yaml`.
    Evaluated three off-the-shelf policies under their own training interfaces (all 3 passed 5 s standing sanity with 0
    falls) on the 10-trial P8 / G3 benchmark (`multiply` primary, `default` secondary):
    - **A1** (Isaac Lab 3.0 `Isaac-Velocity-Flat-UnitreeGo2`, PhysX, `iter=299`, 48-obs): 3 / 7 (`multiply`), 0 / 7
      (`default`), ineligible (3 falls / 4,109 body-floor contacts; stalls on both in-place yaw trials `+39.1° / -36.1°`).
    - **A2** (Isaac Lab 3.0 `Isaac-Velocity-Rough-UnitreeGo2`, PhysX, `iter=1499`, 235-obs with exact flat-floor
      `height_scan = clip(base_z - floor_z - 0.5, -1, 1)`): 6 / 7 (`multiply`), 5 / 7 (`default`), 0 falls / 0 body-floor
      contacts and clean walking/strafing, but ineligible on pure in-place yaw (`yaw_pos` `44.0 %` / `+117.2°` with
      `0/1/0/1` lift-offs; `yaw_neg` stalled at `0.8 %` / `-51.9°`, `0/0/0/0` lift-offs).
    - **B** (HIMLoco Go2 from `fan-ziqi/rl_sar` `policy/go2/himloco`, 45×6=270 newest-first history, `FL/FR/RL/RR`
      order, `kp=40, kd=1, tau_lim=33.5 Nm` explicit PD clamp): 4 / 7 (`multiply` and `default`), 0 falls / 0 body-floor
      contacts and accurate straight walking (`100.8 / 97.0 / 98.7 %` at `z=0.271–0.289 m`), but ineligible on pure
      in-place yaw (`yaw_pos` `1.8 %` / `+18.7°`, `yaw_neg` `0.6 %` / `-25.2°`, `0` lift-offs).
    - **Selection outcome:** `go2_flat_yaw_g3b` is the only candidate passing the pre-declared eligibility gate (`0`
      falls, `0` body-floor contacts, both in-place yaw directions `>= 70 %` and `>= 90°`) and therefore remains the
      simulator's default Go2 policy under `multiply` floor friction (`0.8 / 0.6`).
  - The part G re-run with the edited P8 script is bit-identical in all telemetry (35,879 fields; only paths, time
    stamps and video file sizes differ), so the opt-in foot-contact clause does not change the default behaviour.
  - Isaac Lab 3.0 integration notes: `IsaacLab 3.0.0` + `isaacsim 6.2.0.0` + Python 3.12 in their own venv; its exported
    spawn fragments (`func:` keys, lists) and renamed actuator limits are not understood by Isaac Sim 6.2's
    `PolicyEnvConfig` / runner, so the task pins the older classes and gives the limits under both names.
- Step 1: enrollment capture of one character (from P6) for the downstream avatar check.
  - Capture done (`scripts/enroll/e1_capture.py`, `configs/e1_capture.yaml`, preview `scripts/enroll/e1_preview.py`):
    F_Business_02, static A-pose, 360 deg root turn, 900 frames at 30 Hz, matte wall / floor, one dome light, 100 % valid
    depth, whole body in view on every frame. One `rep.orchestrator.step()` per frame pairs rgb / depth / mask with the
    pose of the same frame (checked with 40 deg yaw jumps: joints in mask 1.000 current vs 0.866 previous frame; the
    skinned-mesh test on the capture itself peaks at offset 0).
  - Character height: use the union of the Mesh extents (1.607 m, equal to the skinned mesh). The bound of the character
    prim (1.73 m) includes the SkelRoot skeleton padding and reaches 12 cm below the floor.
- Step 2: `corner` indoor build + static maps; check: zero intrusion into the ROI, flow anchors aligned < 1 cm.
  - Built (`scenes/corner_builder.py`, `scripts/build_corner_step2.py --props none|b1b2|both --env indoor`,
    `configs/corner_indoor.yaml`, `core/frames.py`, `core/static_map.py`, CPU tests
    `tests/test_step2_frames_and_corner.py`): 27 wall boxes (3.5 m), ceiling, UV-mapped meshes, optional props
    layer `/World/Props_B1B2` (3 pillars 0.80 m, 2 tables, 4 chairs) with `gridmap_roi_b1b2.npz` +
    `props_footprint.json`; ground-truth depth-sweep 3 cm `.ply` maps (1.14 M / 1.18 M points). Both builds and
    sweeps take ~30 s each on one GPU.
  - Geometry, export, map schema, coverage (100 % in 0.15-2.0 m on 10 held-out views) and static rejection pass.
  - Open: the closed corridor is strongly UNDER-EXPOSED with the `diffuse_bright` preset (mean luminance 3-8 / 255:
    the ceiling blocks the dome light, the 12 rect panels at intensity 1400 are too weak, auto exposure is off), and
    `Wood/Walnut_Planks.mdl` does not exist in the 6.2 assets (table tops / chair seats get an invalid material; the
    builder's MDL fallback does not catch it because the create command reports success). Lighting / material fix =
    a new, separately checked run.
- Step 3: WalkerBackend + corner crowd (10 / 20 walkers, 60 s, deterministic seeds, no wall penetration).
- Step 4: RobotBackend (physics Go2), collision, terminator, exporter; check: exported sequences load downstream,
  FB2 `metrics.py` runs on the logs.
- Step 5: open-loop export of corner episodes for the downstream pipeline; then the prop sublayer (pillars, tables,
  chairs, door) for occlusion / contact scenarios.
- Step 6: closed loop (follower in the loop) + FB2 baselines. Step 7: outdoor variant, `passage` / `plaza` / `park`.

## 8. Licences
- FB2 code and scene data: MIT (keep the notice in `THIRD_PARTY_LICENSES/` when code is adapted).
- This repo: MIT (`src/package.xml`).
- Isaac Lab: BSD-3-Clause (Copyright (c) 2022-2026, The Isaac Lab Project Developers). Not vendored; `training/` imports
  it. `training/go2_flat_yaw/mdp.py` and `training/go2_flat_yaw_g3/mdp.py` adapt reward functions and keep the copyright
  notice.
- NVIDIA USD assets (characters, environments, Go2) and Isaac Lab Nucleus pretrained checkpoints (`Isaac-Velocity-{Flat,Rough}-UnitreeGo2_physx_none_rsl_rl.pt`):
  NVIDIA Omniverse / Isaac Sim Additional Software and Materials License. Never commit `.usd` assets or pretrained `.pt`
  binaries; load assets from the asset root and download pretrained checkpoints at run time via
  `scripts/download_external_policies.py`.
- `fan-ziqi/rl_sar` deployment code & Go2/HIMLoco YAML configs (`policy/go2/base.yaml`, `policy/go2/himloco/config.yaml`):
  Apache-2.0 (Copyright (c) 2024-2025 Ziqi Fan). Not vendored; downloaded at run time via
  `scripts/download_external_policies.py`.
- HIMLoco (`Sage-PhysicalAI/HIMLoco`, formerly `OpenRobotLab/HIMLoco`; Go2 checkpoint `himloco.pt` distributed via
  `rl_sar`): **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**
  (Copyright (c) 2024 Junfeng Long, Zirui Wang). Non-commercial academic research use only; never committed to this
  public MIT repository (downloaded at run time via `scripts/download_external_policies.py`).
- FB2 third-party baselines (OA-VAT and TrackVLA without licence, KPR Hippocratic 3.0, YOLO AGPL, ...): never vendored;
  run from an external checkout.

## 9. Open questions
1. Go2 policy: resolved in G4 (`go2_flat_yaw_g3b` selected under `multiply` floor friction `0.8 / 0.6` as the only
   candidate passing the in-place yaw eligibility gate; note its remaining minor trade-off of slow `straight_0p3`
   `~0.09 m/s` and planted `FL` foot during `yaw_pos_0p6`).
2. Character turns: whole-body snaps of 10-28 cm at lane-end turns with behavior.core (Step 0 P5); whether a softer
   turn command (earlier direction change, `idle(facing)` before reversing) removes them is untested.
3. Annotator latency: pairing of images / masks with the poses they were rendered from (Step 0 P5; Step 4 check).
4. Wall time: ~0.5-0.6 x real time at 30 Hz with 20 characters; render dominates (Step 0 P5).
