# Self-Driving Car v2: Design

Status: agreed direction, not yet implemented.
This document is the reference for the v2 rewrite. When the code and this document disagree, fix one of them in the same PR.

**Revision 2.** Updated after an independent review. Main changes:
- Learning comes before the full interface.
- Cloud training is built offline-first, then live.
- Drift reward is measured as rear-tyre slip.
- Reward terms are stored separately and recomputed with sampled weights.
- The environment core is batched.
- LiDAR uses sphere tracing.
- Missing physics details are specified.
- There is a hardware-only observation profile.

---

## 1. Goals

1. **One generalist driver.** A single trained model that drives any car profile, with drift physics on or off and any mix of reward weights, without retraining. The settings are inputs to the model, not switches between models (section 8).
2. **Robotics-ready simulation.** Metric units, an occupancy-grid map, a simulated 2D LiDAR and car physics that match how real robot cars are modelled, so the policy can later run on a real RC car through ROS 2.
3. **A real tool, not a script.** Draw tracks by hand with zoom and pan, customise cars from a PNG, tune rewards with sliders, train locally or on a cloud GPU, and browse a library of recorded episodes.
4. **Readable and maintainable.** Each learning algorithm is one self-contained file. The simulation has no graphics code and is covered by tests.

## 2. Principles

- **The simulation knows nothing about drawing.** `sim/` is plain Python, numpy and numba. The window reads sim state and draws it. Training runs without a window.
- **Batched first.** The simulation steps N cars at once as arrays. A single car is the N = 1 case, not a separate implementation.
- **Simulated time, never wall-clock time.** The sim advances in fixed steps. A slow computer means slower training, never different physics.
- **Settings are data.** Car, physics, sensors, rewards and training settings are versioned files. Every run stores the exact settings it used.
- **Standard interfaces.** Adapters expose the core as a Gymnasium environment and as a Stable-Baselines3 vector environment, so any RL library can be used against it, including as a correctness check (section 9.6).
- **SI units and ROS conventions.** Metres, seconds, radians. x forward, y left, angles counter-clockwise (ROS REP 103).
- **No pickle, no eval.** Files are JSON, PNG and `.npz` (always loaded with `allow_pickle=False`). Nothing loaded from a file can run code.

## 3. Architecture

```
            ┌──────────────── ui/ (pyglet) ─────────────────┐
 mouse/kbd ─►  window · camera · bottom menu · track editor │
            │  views draw sim state; never modify physics   │
            └───────────────┬───────────────────────────────┘
                            │ reads state / sends commands
 ┌───────────── sim/ (python + numpy + numba) ───────────┐
 │ track (filled grid + signed distance field + centre   │
 │ line) · car (profile, footprint, physics) · lidar ·   │
 │ reward terms · BatchedEnv (N cars)                    │
 └───────────────┬───────────────────────────────────────┘
                 │ obs, reward terms, terminated, truncated
 ┌───────────────▼───────────────┐     ┌──────── cloud/ ─────────┐
 │ training/ (context sampling,  │     │ worker.py on Kaggle etc. │
 │ curriculum, trainer, eval)    │◄───►│ run folder · live link   │
 │ agents/ddqn.py · agents/sac.py│     └──────────────────────────┘
 └───────────────┬───────────────┘
                 │ episodes, checkpoints
         library/ (run store, replay)
```

### Package layout

```
src/sdc/
  __main__.py          python -m sdc  (app)   |  python -m sdc train ... (headless)
  settings.py          dataclasses for every settings file + load/save + schema versions
  paths.py             data folder location (platformdirs, overridable)
  geometry.py          frames, segments, polylines, smoothing, offsets, projection (numpy arrays)
  sim/
    track.py           Track: centre line, widths, filled grid, signed distance field, checkpoints, progress
    track_gen.py       random track generator + cached track pool
    car.py             CarProfile, scaling rules, footprint from PNG or explicit polygon
    physics.py         kinematic and dynamic models, blending, integrator (numba)
    collision.py       car outline samples checked against the distance field
    field.py           compiled distance-field lookups shared by collision and the LiDAR
    lidar.py           sphere-traced LiDAR on the distance field (numba)
    rewards.py         reward terms (returned separately, never pre-summed)
    env.py             BatchedEnv: N cars, reset/step on arrays, autoreset, observation profiles
    adapters.py        GymEnv (N = 1, Gymnasium) and SB3 VecEnv adapters
  agents/
    base.py            Agent interface (section 9.5) — interface only
    ddqn.py            Double DQN, one self-contained file
    sac.py             Soft Actor-Critic, one self-contained file
  training/
    context.py         samples car/physics/reward contexts; curriculum stages
    trainer.py         training loop, reward relabelling, evaluation, checkpoints, resume
    demos.py           recording human drives as demonstrations
  library/
    store.py           runs, episodes, checkpoints on disk
    recorder.py        captures episodes from the env
  jax/                 the same pipeline on the GPU (section 10.7); mirrors the layout above
    sim/               track, physics, collision, lidar, env: BatchedEnv in JAX, thousands of cars
    agents/sac.py      SAC as pure functions, compiled with XLA
    training/trainer.py  JaxTrainer: simulation and updates in one compiled loop
  cloud/
    protocol.py        message types, versions, sequence numbers
    client.py          laptop side: import runs, live session, tunnel/relay
    worker.py          single-file bootstrap that runs in the cloud
    kaggle.py          pushes the worker as a Kaggle script, follows it, downloads the runs
  ui/
    app.py             SimulatorWindow (pyglet.window.Window)
    camera.py          world↔screen transform, zoom, pan, follow
    scaling.py         DPI / UI scale
    input.py           focus model and shortcut routing
    widgets.py         Label, Button, Toggle, Slider, Panel, layout (more added when needed)
    menu.py            bottom menu bar and its panels
    editor.py          one-stroke track drawing
    views.py           TrackView, CarView, LidarView, HUD
  assets/              shipped inside the package so installs find them
    cars/<name>/car.png + car.json
    tracks/*.track.json
    fonts/             bundled fonts with open licences
tests/
docs/
```

Context sampling and curriculum live in `training/`, not in the simulator. Runs, models and episodes live in the data folder outside git (section 14).

## 4. World and units

| Thing | Representation |
|---|---|
| Length | metres |
| Time | seconds |
| Angles | radians internally, degrees in the UI |
| Frame | x forward, y left, yaw counter-clockwise from +x |
| Map | occupancy grid stored with its resolution, default 0.05 m per cell (a common SLAM default) |
| Default car | 0.9 m × 0.5 m (a large 1:5 RC car); every size is a car setting, so a measured real car can be used instead |

The screen never defines the world. A track is the same size in metres on every monitor; only the camera changes (section 12).

## 5. Track

### 5.1 Format

`*.track.json`:

```json
{
  "schema": 1,
  "id": "hairpins",
  "closed": true,
  "centerline": [[x, y], ...],
  "width": [w0, w1, ...],
  "resolution": 0.05,
  "start": {"index": 0, "direction": 1}
}
```

The centre line is the source of truth. The grid and distance field are derived from it and cached next to it. Every track also has a content hash, stored in episode records (section 11).

### 5.2 Derived data

- **Filled occupancy grid:** everything outside the track corridor is occupied, as in a real robot map. Walls are the borders between free and occupied, not thin lines.
- **Signed distance field (SDF):** distance to the nearest wall, positive in free space and negative inside walls. It is computed once with a Euclidean distance transform. Collision, LiDAR and some reward terms all read from it.
- **Checkpoint gates:** across the track every N metres, generated automatically.
- **Progress:** the car's position projected onto the centre line, in metres from the start.
  - The projection only searches a window of segments around the previous projection, so it can never jump to a nearby parallel straight (for example at a hairpin).
  - On closed tracks, progress wraps at the lap length, and lap count is tracked separately.
  - Reward uses the change in progress.

### 5.3 Drawing a track with one stroke

1. Hold the left mouse button and draw. The stroke is the centre line.
2. Points are resampled to even spacing and smoothed (Catmull-Rom).
3. Both walls are previewed live at the current width. **Shift + scroll** changes the width from that point on; plain scroll always zooms.
4. **Validation runs on the smoothed curve**, because smoothing moves it:
   - **No overlap:** every point stays at least `width_here/2 + width_there/2 + margin` from every earlier, non-neighbouring part of the stroke.
   - **No knots:** the curvature radius stays above half the local width, or the inner wall would fold.
   - A failing point is refused and the preview turns red. When the cursor returns to a valid spot, the **joining segment** is validated too before drawing resumes.
5. Ending the stroke near the start snaps it closed into a loop. The closing join and the width change across it are validated like any other part. Open tracks (start to finish) are allowed too.
6. The camera pans automatically when the cursor is near the window edge while drawing, so tracks can be larger than the screen.
7. **Undo** removes the stroke back to the previous pause, meaning the last point where the mouse rested for over 0.3 s or the last 2 m, whichever is shorter. Redo restores it.
8. **Continue from end** reopens a saved open track for more drawing. Dragging individual points is a later addition.

### 5.4 Random tracks

`track_gen.py` makes closed tracks from the convex hull of random points with their edges pushed in and out, smoothed along the outline, with random widths, then validated with the same rules as hand drawing, plus a minimum bend radius (default 2 m) so every corner is drivable. Generated tracks go into a cached pool, so training picks from the pool and never rasterises a track per episode. Training uses generated tracks from the start (section 9.8).

## 6. Car

### 6.1 Car profile

`src/sdc/assets/cars/<name>/car.json` next to `car.png`:

```json
{
  "schema": 1,
  "id": "rc-red",
  "image": "car.png",
  "length": 0.9,
  "width": 0.5,
  "wheelbase": 0.33,
  "cg_to_front": 0.16,
  "mass": 9.45,
  "yaw_inertia": "auto",
  "max_steer_deg": 24,
  "max_steer_rate_deg_s": 400,
  "max_speed": 8.0,
  "max_reverse_speed": 1.5,
  "max_accel": 6.0,
  "max_brake": 9.0,
  "tyre": {"mu": 1.0, "B": 7.0, "C": 1.6},
  "footprint": "auto"
}
```

Two cars are built in: `red`, a grip car on rubber tyres, and `drifter`, set up like an RC drift chassis: hard plastic tyres (mu 0.55), 45° of steering lock for counter-steer, rear drive and a rear-biased brake (`brake_front` 0.3). It holds a steady 10-25° slide on partial throttle where `red` grips, and spins if floored. Set `"car": "drifter"` in a run's settings.

**Scaling rules** when only the size changes (each can be overridden):
- wheelbase and `cg_to_front` scale with length
- mass scales with length × width × a fixed height (constant density)
- yaw inertia is `mass · (length² + width²) / 12`, a uniform box

### 6.2 Collision shape follows the car image

The car does **not** collide as a rectangle. Its collision shape follows the drawn car:

1. Read the PNG's alpha channel (Pillow) and threshold it (default alpha > 50%, adjustable).
2. Trace the outer contour of the opaque pixels (marching squares, scikit-image `find_contours`).
3. Simplify it to about 8–24 vertices (Douglas-Peucker), keeping concave parts such as the gap between a wing and the body. It is not a convex hull.
4. Scale it to the profile's length and width, centred on the car's reference point.
5. Save it as the car's **footprint polygon** in the profile cache.

`"footprint"` can also be an explicit list of points in metres. That is how a real robot's footprint is defined (measured, as in ROS Nav2), and it overrides the PNG.

The Car panel draws the footprint over the image so the match can be checked. Soft shadows or glows in a PNG show up straight away and are fixed by raising the threshold. For compact cars at 5 cm map resolution the traced shape behaves much like a box. It matters for unusual shapes, and it keeps the image and the collision in agreement.

**Collision test:** rotate and translate the footprint, sample points along its edges (spacing ≤ grid resolution) and read the SDF at each one. Any value ≤ 0 is a crash. It runs in numba, every physics substep by default. If benchmarks require it, collision runs every k substeps with a safety margin of at least `max_speed · k · dt` added to the footprint.

### 6.3 Physics

Both models share one interface `step(state, controls, dt) -> state` and run in numba over all cars at once.

**Grip model (drift off): kinematic bicycle.** The tyres never slide. The rear tyre slip angle is zero by definition.

**Drift model (drift on): dynamic bicycle.**
- State: position x, y; yaw ψ; body velocities vx (forward), vy (sideways); yaw rate r; steering δ; the motor's delivered throttle; the slip angles the tyres have built up.
- Slip angles: front `αf = δ − atan2(vy + lf·r, vx)`, rear `αr = −atan2(vy − lr·r, vx)`. The tyres reach them with a lag over `tyre.relaxation` metres rolled (relaxation length, default 5 cm), which damps sudden transients as real tyres do.
- Lateral tyre force from a simplified Pacejka curve `F = μ·N·sin(C·atan(B·α))`. It grows with slip, peaks and then falls, which is what lets the rear break loose.
- **Load transfer:** the normal loads shift with longitudinal acceleration, `ΔN = m·a·h/L` with the centre-of-gravity height `cg_height` (default 12% of length). Braking loads the front and lightens the rear, so braking into a corner rotates the car (trail braking) and lifting off can step the rear out; power loads the rear. Sideways, the outer tyre of each axle takes load from the inner one; with tyre load sensitivity (`tyre.load_sensitivity`, friction falling with load) the pair then grips less than the axle would alone, so a tall car corners with less grip, as real ones do.
- Longitudinal force from throttle and brake, brakes split by the current loads. The combined force per tyre is limited to `μ·N` (friction circle), so braking or accelerating in a turn reduces grip; power oversteer and front lock-up (understeer) come out of it.
- **Handbrake, proportional:** it pulls the rear wheels back with up to `handbrake` × the rear tyres' static grip. A light pull brakes the rear and, through the friction circle, already eases its sideways grip; once the pull beats the rear grip, the wheels lock: a locked wheel spends all its grip on friction against the way it slides, so the rear swings out.
- **Drive:** the motor follows the throttle with a first-order lag (`motor_lag`, 60 ms), on top of the servo's steering rate. Rolling drag plus air drag (`drag` × speed²). The motor curve is calibrated so that full throttle really reaches `max_speed` against both drags (before this, every car topped out near 4.8 m/s of its rated 8).
- **Drivetrain:** `drive_front` splits the motor force between the axles (0 rear drive, 1 front drive, between for 4WD); braking stays on both. On low grip, power at the rear swings the tail out and power at the front pushes the nose wide, as on a real car.
- **Brake bias:** by default the brakes split by axle load, which is ideal. `brake_front` fixes the split as real brake lines do (an RC car's motor brake acts on the driven axle only): biased to the rear, hard braking into a corner overloads the rear tyres and swings the car round, the entry a drifter uses; biased to the front, it pushes wide.
- **Surface:** optional low-grip patches (`surface`, dust or a wet spot) scale μ where they lie, fading out at their edge. They are drawn in the viewer but not observed, as a driver doesn't see them either.
- **Low speed:** below a blend speed the model blends into the kinematic model, as F1TENTH's simulator does. The blend speed is chosen from the time step so the dynamic model stays stable above it (starting value 1.5 m/s at 200 Hz). A test sweeps speeds and steering to prove there is no blow-up.

**Integrator:** semi-implicit (symplectic) Euler at 200 Hz. It is checked against RK4 in tests, and RK4 is a setting if accuracy problems appear.

**Steering:** the action is a target steering angle. The steering moves towards it at most at `max_steer_rate_deg_s`, like a real servo.

**Reverse:** holding brake (negative throttle) at a standstill drives backwards up to `max_reverse_speed`. Slip-based checks are disabled below the blend speed and when moving backwards (section 9.2).

**Timing:** physics substeps at 200 Hz. The agent acts at 20 Hz and its controls are held in between. Both rates are settings.

**Drift toggle:** "drift off" selects the grip model (with the same motor lag and drag), and the handbrake then acts as an ordinary proportional brake on the rear wheels. "Drift on" selects the dynamic model with the locking handbrake. The toggle is also an input to the model (section 8), so one model handles both.

## 7. Sensors, observation, actions

### 7.1 LiDAR

- 2D, field of view 270° by default, **fixed 32 beams** (the beam count is part of the model's input shape and does not change with the car).
- Range 10 m, Gaussian noise 1% of distance, optional beam dropout.
- **Scan rate** is a setting (default 10 Hz, like common low-cost LiDARs). Between scans the agent sees the last scan. **Latency** (observation and action delay buffers) is also a setting from the start.
- **Sweep** (`sweep`, on in the hardware experiment): a spinning LiDAR fires its beams one after another across the scan, so at 8 m/s the first beam of a 10 Hz scan left from 0.8 m behind the last. Each beam is traced from the pose the car had when it fired, rewound along its current motion, which bends walls the way real scans do at speed.
- **Sphere tracing:** each beam advances by the SDF value at its current point until it is within a small tolerance of a wall or reaches the range limit. That is typically 10–30 steps instead of up to 200 cell steps, and runs in numba across beams and cars.
- Mounted at a configurable point on the car (default: front centre).

### 7.2 Observation profiles

All values scaled to roughly [-1, 1]. The profile is a setting stored with every model.

| Group | `sim` profile | `hardware` profile |
|---|---|---|
| LiDAR | 32 distances ÷ range | same |
| Motion | forward speed, sideways speed, yaw rate | wheel speed, yaw rate and forward and sideways acceleration (IMU) |
| Controls | current steering, last throttle/brake, last handbrake | same |
| Track | heading error and offset from the centre line | none |
| Context | car length, width, mass, grip, max speed, drift on/off, reward weights | same, **without grip** |

- **`sim`** is the default for development. It contains values a real car can't measure directly: sideways speed needs an estimator, and map-relative values need a localiser on a known map.
- **`hardware`** uses only what a real RC car can measure: LiDAR, an IMU and wheel speed. Its speed is the rear wheel encoder's, which reads zero while the handbrake locks the wheels even as the car slides on, and runs ahead of the car when power spins the wheels on low grip (the drive force the tyre cannot pass on sets the slip). The accelerometer is how it can feel a slide: sideways acceleration that differs from speed × yaw rate means the slide is growing or shrinking. It's the target for the policy that eventually runs on the robot (section 16).

### 7.3 Actions

One action format for every setting, so one model fits all:

- **Continuous (SAC):** steering target ∈ [-1, 1], throttle/brake ∈ [-1, 1] (negative is brake, then reverse at standstill), handbrake ∈ [0, 1] (proportional).
- **Discrete (DDQN):** 5 steering levels × 3 throttle (accelerate, coast, brake) × 2 handbrake = 30 actions. Five levels give the finer correction that holding a slide needs.

With drift off, the handbrake is a rear brake (section 6.3). The format never changes.

## 8. One model for all settings

The model is a **conditioned policy**: the settings are part of its input (the context in 7.2). In training, `training/context.py` samples a context for every episode:

- car size, mass, grip and top speed from ranges around the available profiles (domain randomisation)
- drift on or off
- reward weights, including the drift weight, from ranges

The model learns "given this car, this physics and these priorities, drive like this". Afterwards you set the context and the same model behaves accordingly: raise the drift weight and it drifts more, lower it and it drives cleanly.

Related research:
- universal value function approximators (Schaul et al., 2015)
- reward-weight-conditioned multi-objective RL with diverse experience replay (Abels et al., 2019)
- domain randomisation (Tobin et al., 2017)

### 8.1 Making it learnable

- **Reward terms are stored separately, not as one number.** Each transition in the replay buffer keeps the vector of reward terms φ (progress, speed, time, crash, drift).
- **Relabelling:** when a batch is sampled, the trainer draws fresh reward weights w for some of it and computes `r = w·φ` on the spot, feeding those same weights into the model's context input. One drive then teaches the model under many weight settings. This follows Abels et al.'s diverse experience replay, and it is only possible because the terms are stored separately.
- **Steady reward scale:** `r` is divided by the sum of the weights' magnitudes, so different weight settings don't change the size of the targets by orders of magnitude.
- **Staged conditioning (curriculum):**
  1. One car, grip model, fixed weights.
  2. Car and physics context randomised.
  3. Drift on/off.
  4. Reward weights randomised.

  Each stage starts when evaluation on the previous stage passes a threshold.

  As built (`training/context.py`): stage 1 is the run's own settings; stage 2 mixes in drift off (`drift_share`); stage 3 samples reward weights per episode and relabels `relabel_share` of each batch, keeping the rest at the weights they were driven with. Car randomisation (stage 2 here) waits until the physics takes per-car parameters. `experiments/generalist/style.py` checks the result: the same policy under five styles.

### 8.2 Limits

- It generalises **within the ranges it was trained on**. A car twice as big as anything seen in training is a guess. The training ranges are settings, and the UI warns when a setting is outside them.
- Adding a new kind of setting later changes the input size. That needs a new model, which can start from the old one's weights (fine-tuning).
- A generalist needs far more training than a specialist. Phase 9 is where the long, unattended cloud runs pay off. It is also the most research-like part of the project, so it comes after everything else works (section 17).

## 9. Learning

### 9.1 Reward terms

Per agent step the environment returns the terms. The trainer combines them with the weights:

```
φ = ( Δprogress,  v_forward / v_max,  1,  crashed,  drift_term,  jerk,  g_force )
r = ( w_progress·φ1 + w_speed·φ2 − w_time·φ3 − w_crash·φ4 + w_drift·φ5 − w_jerk·φ6 − w_g·φ7 ) / Σ|w|
```

- **Comfort terms.** `jerk` is |Δsteer| + |Δthrottle| per step (0 to 4). `g_force` is the g the passengers feel times the step length, from the body acceleration, capped at 2 g so a crash (the car stops in one step) doesn't read as a huge spike. Both default to weight 0. Evaluation reports `mean_g` and `jerk` (per second) next to laps, so comfort can be read without training on it.
- **New terms are appended** to `rewards.TERMS`, never inserted. The reward weights are part of the model's context input, so a model trained before still sees the same leading columns. Loading and resuming such a model by widening its first layer with zero rows is being added on another branch.

- `w_speed` defaults to 0, because progress already rewards speed along the track. When non-zero it is small: on its own it can pay for zig-zagging or scraping along walls.
- **Stopping is never cheaper than crashing.** A stall ends the episode like a crash, but seconds later, and discounting shrinks a later penalty. Waiting n steps and then crashing costs `w_time·(1 − γⁿ)/(1 − γ) + γⁿ·w_crash`, which is at least `w_crash` exactly when `w_time ≥ w_crash·(1 − γ)`. The settings check enforces this; the defaults (crash 10, time 0.05, γ 0.995) sit on the boundary, so parking, idling and crashing all cost the same and only progress beats them. Our first runs used time 0.005 and the agent learned to park (62 of 64 evaluation episodes ended in a stall). Reward-weight sampling in Phase 9 must respect the same bound.

### 9.2 Drift reward

Drift is measured by the **rear tyre slip angle αr**: how much the rear tyres slide sideways. In the grip model αr is exactly 0, so drift can't be rewarded with drift off. The body slip angle is not used, because a gripping car already has a body slip of about 13° at full steering.

```
controlled = clip((|αr| − α_min) / (α_max − α_min), 0, 1)       α_min ≈ 4°, α_max ≈ 25°
drift_term = drift_cap · controlled · max(v_forward, 0) · dt_agent · [Δprogress > 0] · [vx > v_blend] · [drift on]
```

`drift_term` is in metres, like Δprogress: the distance driven while sliding, times `drift_cap` (a setting, default 1.5). It can never exceed `drift_cap · v_max · dt_agent` per step.

- **Paid only while moving forward and making progress**, scaled by forward speed, and only above the blend speed. Spinning on the spot or reversing pays nothing.
- **Spin:** a body slip angle above about 60° while vx > v_blend ends the episode as a crash. It is not checked at low speed or in reverse, where the angle is meaningless.
- **The cap still lets a high drift weight win.** At the maximum weight, drifting can pay up to `drift_cap` times what clean progress pays per step. Drifting through a corner can therefore beat a faster clean line, while a runaway reward is impossible. With weight 0 drifting is never rewarded, and the agent drives cleanly.

### 9.3 Episode end: terminated versus truncated

- **Terminated:** crash, spin, stall (no progress for N seconds, penalised like a crash), finished an open track. There is no bootstrap from the next state.
- **Truncated:** time limit only. The learning target bootstraps from the next state.

Stalls are terminations so that stalling is never free, even with `w_time = 0`. The legacy code treated timeouts as crashes, which taught the agent that running out of time was fatal.

### 9.4 Shared hyperparameters

| Setting | Default | Note |
|---|---|---|
| Discount γ | 0.995 | ~10 s horizon at 20 Hz |
| Replay ratio | 0.25 | gradient updates per **transition** (with 16 cars: 4 updates per batched step) |
| Batch size | 256 | |
| Learning starts | 10,000 transitions | |
| Replay size | 1M transitions | float32 |
| Network | MLP 256-256, layer norm, ReLU | |
| Evaluation | every 50,000 transitions | deterministic actions, fixed seeds and tracks |

All step counts are counted in **transitions** (one car, one agent step), never in batched steps.

### 9.5 Agents: one file each

Each algorithm is a single readable file containing its settings, network, replay buffer, agent and the update step. The paper's equations sit as comments next to the code.

`agents/base.py` defines the interface the trainer uses:

| Method | Purpose |
|---|---|
| `act(obs, context, deterministic)` | choose actions for a batch of cars; deterministic for evaluation |
| `add(transitions)` | put transitions in the replay buffer: env steps and demonstrations alike |
| `update(weight_sampler)` | one gradient step, with reward relabelling |
| `state()` / `load_state()` | everything needed to resume, including the replay buffer |
| `save_policy()` / `load_policy()` | weights only, for viewing and deployment |

**Backend:** Keras 3 on TensorFlow (2.16 or newer). Update steps use `tf.GradientTape` inside `tf.function`, never `.predict()`/`.fit()` per step. This ties the update code to the TensorFlow backend; the trade-off is accepted. Models are plain Keras layers, with no Lambda or custom layers, so they load with safe mode on.

**`ddqn.py`: Double DQN (van Hasselt et al., 2015)**
- Target (paper eq. 4): `y = r + γ · Q_target(s', argmax_a Q_online(s', a)) · (1 − terminated)`.
- Optional n-step returns (`n_step`, as in Rainbow): `r` is the discounted sum of the next n rewards and `γ` becomes `γⁿ`, cut short at an episode end. The terms are summed the same way, so relabelling stays exact. Default 1: uncorrected n-step learned slower in our runs (0.38 vs 1.36 laps after 400k transitions).
- Hard target copy every 2,000 gradient updates (setting).
- ε falls linearly from 1.0 to 0.01 over a set number of transitions; evaluation uses ε = 0.001, as in the paper's tuned version. ε exists only in this agent.
- Huber loss, Adam, gradient clipping.
- **Reward scale** (default ×10, for learning only): rewards are divided by the total weight, so a step of good driving is worth ~0.015 and the 30 action values sat closer together than the network's noise. Scaling learned ~100k transitions earlier and about doubled the final score.
- **Averaged policy** (`average_decay` 0.999): acting, evaluation and the saved policy use an exponential moving average of the online weights; the target net still copies the online one. It smooths policy churn (the greedy action flipping between updates) without slowing learning, unlike soft target updates, which learned much worse in our runs.
- Learning rate 1e-4: 3e-4 collapsed one seed of two.
- Role: the first agent, to prove the whole pipeline end to end, and a baseline.

**`sac.py`: Soft Actor-Critic (Haarnoja et al., 2018)**
- Continuous steering, throttle and handbrake, twin critics, automatic entropy tuning.
- One-step targets (no n-step), soft target updates (tau 0.005), `reward_scale` 10 for the same reason as DDQN. Actions are tanh-squashed to [-1, 1]; the handbrake is the positive half (`handbrake_rest` "off"), so a neutral output leaves it off. Schema-1 runs mapped [-1, 1] to [0, 1], which put a neutral output at half handbrake once the handbrake became proportional; they keep that mapping. Recorded demos (discrete indices) go into replay as their controls.
- Role: the main driver for drift as a skill and for the generalist model.

### 9.6 Checking our agents

Through the Stable-Baselines3 vector adapter, SB3's DQN and SAC train on the same environment as a reference.

**"Matches the reference"** means our final evaluation score is at least 90% of SB3's, with the same transition budget, averaged over 3 seeds. If SB3 learns and ours doesn't, the bug is ours. This is a test tool only (SB3 uses PyTorch) and isn't part of the app.

### 9.7 Many cars at once

`BatchedEnv` runs N cars (default 16) on the same track. Cars don't collide with each other, and each runs its own episode with automatic reset. The policy decides for all cars in one batch. In the viewer they appear as a swarm, with the focused car highlighted.

### 9.8 Training practice

- **Evaluation:** "best model" is chosen by evaluation score, not by lucky training episodes, as the paper does.
- **Many tracks from the start:** random start points, both directions, tracks drawn from the generated pool and the hand-drawn tracks, so the agent learns to drive instead of memorising one track. Evaluation includes tracks never used in training.
- **Demonstrations:** drives recorded in Drive mode (Drive > Record) are saved to the `demos` folder. A run lists them by name in `TrainSettings.demos`, and they go into the replay buffer before training starts, as single steps with the keys snapped to the nearest discrete action. They do not count toward the run's transition budget or its exploration schedule.
- **Checkpoints and resume:** written beside the previous checkpoint and swapped in when complete, so a crash while saving never leaves a broken one. They hold model weights, optimiser state, ε (DDQN), step counters, settings, random-number state, and **the replay buffer**. The buffer is saved compressed, can be hundreds of MB, and can be switched off. Without it, a resumed run briefly performs worse while the buffer refills.
- **Reproducibility:** every run has a seed.
- **Metrics:** written as CSV and TensorBoard logs as well as shown in the app.

## 10. Cloud training

### 10.1 What the cloud is for

For a network this small and a simulator that runs on the CPU, a cloud GPU is **not faster per step** than a laptop. Free cloud machines also have few CPU cores. What the cloud gives is **long, unattended runs** that don't tie up the laptop, which matters most for the generalist model (section 8). Phase 8 starts with a benchmark that compares laptop and cloud throughput, and the defaults (number of cars, CPU or GPU) are set from it.

### 10.2 Step A: offline (built first)

1. The app shows the one-line command for the cloud (10.4).
2. The worker trains headless and writes the standard run folder (section 11) to the platform's output folder (for example `/kaggle/working`).
3. In the app, **Library ▸ Import run** pulls the run folder in. It can import a downloaded folder, or sync from your server once that route exists.

This already gives the full library experience: watch best, watch progress, replay. No live connection is needed.

As built: `sdc cloud <settings file> [--run name] [--commit ref]` prints the notebook line for a pushed commit (the worker's hash taken from that commit). `src/sdc/cloud/worker.py` checks its hash and the Python version, installs `sdc` at the commit, fetches the settings file from the repo at that commit, trains into `<output>/sdc-data`, and zips the run to `<output>/<run>.zip` for `sdc import`. Running the line again resumes the run. `--bench` first prints `sdc bench --train`: simulator transitions/s and SAC updates/s on the device TensorFlow picked. On this VPS (one ARM core per run): 8,500 simulator transitions/s against updates enough for ~120 transitions/s of training. The network updates are the bottleneck by about 70x, so a GPU pays off before the simulator needs to move to JAX.

### 10.2b Kaggle in one command

`sdc cloud <settings files...> --kaggle` pushes the worker as a Kaggle script and runs one settings file per GPU (two T4s). Example:

```
sdc cloud experiments/jax/race_gpu.json experiments/jax/race_disturbed.json --run race --run disturbed --kaggle --wait
```

- The script is the same hash-pinned worker (10.4), started with `--no-deps`: Kaggle's image (Python 3.13, JAX and TensorFlow preinstalled) only needs `sdc` itself, about 10 s.
- Each run gets its own GPU. Live logs are prefixed with the run name.
- `--seconds N` stops every run after N seconds, with a checkpoint, as a safety limit.
- It **refuses to push while that kernel is queued or running.** Versions are never stacked, and the account allows 2 GPU sessions.
- `--wait` follows the kernel, downloads the zips and imports them (`sdc import`). Without it, `kaggle kernels output <kernel>` fetches them later.
- `--kernel` names the Kaggle kernel (default `sdc-<first run>`).

### 10.3 Step B: live

The same worker, with a connection back to the app so episodes and stats stream in as they happen, and the app can pause, resume or stop the run.

A cloud machine usually can't reach a port on the laptop. Home routers (NAT), mobile networks and company firewalls block incoming connections, and the laptop's address changes. An open, unencrypted port is also a security risk. So the laptop's local port is reached through one of these:

| Mode | How | Needs | Built |
|---|---|---|---|
| **Quick tunnel** | The app runs a Cloudflare quick tunnel (`cloudflared`) to its local port and puts the public `wss://` URL into the command. | Nothing: free, no account, no uptime guarantee | first |
| **Relay** | Laptop and worker both connect **outwards** to `wss://<your-server>/relay/<session>`, and the server forwards messages. Works on any network. | The relay route on your server (section 18) | second |
| **Direct** | Worker connects straight to the laptop's IP and port. | Port forwarding, a LAN or a VPN such as Tailscale | as an advanced option |

`cloudflared` is not bundled. On first use the app asks permission, downloads the official release from Cloudflare's GitHub releases page and verifies its checksum.

From the user's side it is the original idea: click Cloud, copy one line, run it in the cloud.

### 10.4 The worker file

The command the app shows, pinned to an exact commit:

```
!curl -sL https://raw.githubusercontent.com/<owner>/<repo>/<commit-sha>/src/sdc/cloud/worker.py -o worker.py && python worker.py --commit <commit-sha> --sha256 <hash> [--connect <url> --code <join-code>]
```

`worker.py` uses only the standard library until it has installed everything else:

1. Checks its own SHA-256 against `--sha256`, so a modified file refuses to run.
2. Checks the Python version. The package supports 3.10–3.12, because cloud platforms differ, even though local development uses 3.11.
3. Installs the package at the exact commit: `pip install "sdc[train] @ git+https://github.com/<owner>/<repo>@<commit-sha>"`.
   - The `[train]` extra does **not** pin TensorFlow. The worker uses the platform's preinstalled, GPU-matched TensorFlow if it is 2.16 or newer, and only installs one if it is missing or too old.
   - Re-running it is safe.
4. Detects the GPU and enables memory growth. Falls back to the CPU with a warning.
5. Detects the platform (Kaggle, Colab, generic) to choose its output folder.
6. Without `--connect`, it trains offline (10.2). With `--connect`, it also connects with the join code and checks that the **protocol version** matches the app's.
7. **Training never waits on the network.** Outgoing messages queue in memory and on disk. If the laptop sleeps, training continues and the app catches up when it reconnects.
8. Writes checkpoints to the output folder in both modes.

### 10.5 Protocol

JSON messages over WebSocket with TLS. Binary payloads (checkpoints, episode batches) are sent as compressed `.npz` chunks.

| Direction | Message |
|---|---|
| worker → app | `hello` (protocol version, package commit, GPU, platform, last acknowledged sequence number) |
| app → worker | `start` (full settings, optional checkpoint to resume from) |
| worker → app | `stats`, `episodes`, `checkpoint`, `eval` |
| app → worker | `pause`, `resume`, `stop`, `update_settings` |
| both | `ack` (highest sequence number received) |

**Delivery:**
- Every worker message has a sequence number.
- The app acknowledges what it has stored.
- After a reconnect the worker resends from the last acknowledged number.
- The app ignores duplicates by sequence number.

**`update_settings`** only changes things that affect *future* episodes: the context **sampling ranges** and the curriculum stage. Viewer-only options are never sent. Anything else needs a new run.

### 10.6 Security

- **Join code:** a random 128-bit token, valid for one session, expiring after 24 hours or when the session stops.
  - Kaggle and Colab notebooks are often shared or made public, which would leak a code typed into a cell. So the app recommends passing it as a platform secret (for example a Kaggle Secret named `SDC_JOIN`), and warns when it is used inline.
- **Data only:** the worker accepts settings, never code, and the app accepts data, never code. There is no pickle anywhere, and Keras models load with safe mode on.
- **Relay token:** the relay route needs its own long-lived token on the laptop side, stored in a local `.env` (git-ignored). The route enforces size and rate limits.
- **Pinned download:** `worker.py` comes from your own repo, pinned to a commit SHA and checked by hash, never from a moving branch or tag.

### 10.7 Training on the GPU (JAX)

The simulator and SAC are rewritten in JAX under `src/sdc/jax`, in the same layout as the package: `sim/{track,physics,collision,lidar,env}.py`, `agents/sac.py`, `training/trainer.py`. The NumPy env works out everything static (context size, parameters, outline samples), so the two stay in step. Settings get a `"jax": {...}` block (`cars`, `steps_per_call`, `final_learning_rate`); with it, `sdc train` uses `JaxTrainer`. The JAX env has the `sim` observation only: no obstacles, delays, randomisation or LiDAR sweep yet.

- **Training runs end to end on the GPU**: thousands of cars, their steps and the SAC updates compiled together.
- **Evaluation exports the actor to Keras** and scores it on the NumPy env. A model trained on Kaggle therefore loads and drives locally like any other.
- **Throughput on a Kaggle T4:** about 4.5-7k transitions/s training (the simulator alone ~465k steps/s), against ~150-280/s on the CPU VPS. The network updates are still the cost, not the simulator.
- **`jax.final_learning_rate`** decays the rate on a cosine from `sac.learning_rate` to this value. `None` keeps it constant.

Findings (Kaggle, 10-minute runs, ~2.5M transitions, 4 evaluation tracks):

- The steadiest recipe is batch 1024 with 1 update per 16 transitions.
- The drift reward peaked at about 7.0 laps and degraded later, with crashes.
- The race reward (progress 1, speed 0.5, time 0.05, crash 10, drift 0) reached 7.78 laps (lr 6e-4) and 7.86 (lr 3e-4), but noisy.
- Race with lr 3e-4 decaying to 3e-5 held 0 crashes from ~1.3M transitions on: best 7.54 and 7.72 laps over 2 seeds, with 32 evaluation drives.
- For scale: ideal laps with the real motor curve are about 8.23 on these tracks, and a pro driver gets 90-95% of that (7.4-7.8). The race recipe is in that range.

Recipe: `experiments/jax/race_gpu.json`, race pay plus the comfort terms (jerk 0.3, g_force 2.0). Over 3 seeds comfort beat race pay alone: best laps 8.06 / 7.69 / 8.21 (mean 7.99) against 7.84 / 7.54 / 7.72 (mean 7.70), with about 40% less control jerk. Smooth inputs keep the car settled, so it carries more speed; the g felt stays the same. `race_disturbed.json` adds the mid-run disturbances.

## 11. Episode library

### 11.1 Storage layout

The data folder defaults to the platform's user data folder (via `platformdirs`); `SDC_DATA_DIR` changes it.

```
<data>/runs/<run-id>/
  settings.json        everything the run was started with
  train.csv            one row per log interval: speed, recent laps, crash rate, losses
  eval.csv             one row per evaluation
  episodes/<n>.npz     every evaluation's drives at n transitions (training/library.py)
  best.keras           the policy with the best evaluation so far
  checkpoint/          weights, optimizer and trainer state (+ optional replay buffer)
```

- An episodes file holds, per evaluation track, the track itself and per step and car: x, y, yaw, vx, vy, yaw rate, steering angle, controls and laps so far, plus each car's final score and how it ended.
- States are stored, not only actions, so replays never depend on re-simulating with exactly the same code.
- Evaluation drives are the ones worth keeping: the same tracks and starts every time and no exploration, so watching them in order shows the progress honestly. About 0.5 MB per evaluation; `keep_episodes: false` turns it off.

### 11.2 Viewing

**Library** panel (6): step through the runs with recorded drives; each shows its algorithm, drift mode, progress and reward weights. **Best** replays the best evaluation; **Earlier** and **Later** step through training. N switches between the evaluation tracks, Tab between cars.

From the command line: `sdc runs` lists runs, `sdc replay <run> [--at N]` opens a replay, and `sdc import <folder or .zip>` copies a run trained elsewhere (Kaggle, another PC) into the library. An import is checked before it shows up, and paths that would leave the run folder are skipped. `sdc view <run>` drives with the run's own car, physics and reward weights.

Later: overlay several episodes as ghost cars, and play a live stream from a cloud run (Phase 8).

## 12. Interface

### 12.1 Window and camera

- A resizable `pyglet.window.Window` subclass with one `Batch` and ordered `Group`s: map, track, cars, sensors, overlays, UI.
- **Zoom:** mouse wheel, centred on the cursor, from about 0.1× to 20×. Pinch on a trackpad also zooms.
- **Pan:** right- or middle-drag, or a two-finger trackpad scroll.
- **F** fits the whole track, **C** toggles following the focused car.
- Edge auto-pan while drawing (5.3).

### 12.2 Consistent on every screen

- The world is in metres and the camera decides the scale, so a track looks the same on a laptop and a big monitor; only the visible area changes.
- UI sizes are written in logical points and multiplied by a UI scale. The UI scale comes from the display's DPI and pixel ratio as reported by pyglet. We use pyglet 2.1, which changed how high-DPI scaling works; the exact behaviour is checked in Phase 4.
- A **UI scale** setting (75%–200%) overrides the automatic value.
- Layout is anchored (bottom bar, top-right HUD) and recalculated on resize, with a minimum window size.
- Fonts are bundled, open-licensed (for example SIL Open Font License), so text looks the same on every machine.

### 12.3 Bottom menu

```
┌──────────────────────────────────────────────────────────────┐
│                                              ┌─────────────┐ │
│              track and car view              │ Ep 412      │ │
│              (zoom, pan, follow car)         │ Score 38.2  │ │
│                                              │ Best 51.0   │ │
│                                              │ Eval 47.3   │ │
│    ┌──── Train ─────────────────────────┐    └─────────────┘ │
│    │ ▶ Start   ⏸ Pause   Speed 1× 4× max │                    │
│    │ Run on: ● Local  ○ Cloud            │                    │
│    │ ☑ Show sensors   ☐ Follow camera    │                    │
│    └─────────────────────────────────────┘                    │
├──────────────────────────────────────────────────────────────┤
│  Track ▴ │  Car ▴ │  Train ▴ │  Rewards ▴ │  Library ▴ │  Drive ▴ │
└──────────────────────────────────────────────────────────────┘
```

| Menu | Contents |
|---|---|
| **Track** | Draw new, width, load, save, clear, continue from end, generate random, undo/redo |
| **Car** | Pick profile, swap image, size, footprint preview and threshold, drift on/off, physics settings |
| **Train** | Start/pause, local or cloud, speed, agent, number of cars, settings |
| **Rewards** | One slider per weight, the drift band and cap, a live breakdown of the current reward terms |
| **Library** | Runs, episodes, import run, watch best, watch stream, progress view |
| **Drive** | Drive with the keyboard (arrows, Space = handbrake), record as demonstration |

**Speed** (local training):
- **1×** throttles training to real time so it can be watched as it learns.
- **4×** throttles it to four times real time.
- **max** runs unthrottled, and the viewer shows sampled frames.

Cloud runs are always unthrottled; speed only affects playback there.

Behaviour: one panel open at a time; Esc or a click outside closes it; each menu has a shortcut (1–6); panels scroll when they don't fit.

### 12.4 Input and focus

`ui/input.py` routes every key and mouse event in this order:
1. the focused text field, if any (it captures all keys, so shortcuts don't fire while typing)
2. the open panel
3. the active tool (editor or Drive mode)
4. the camera
5. global shortcuts

Space belongs to Drive mode (handbrake) and is never used for panning. Shift + scroll sets width in the editor; plain scroll always zooms.

### 12.5 Widget kit, built in stages

A small kit on pyglet shapes and labels in `ui/widgets.py`. Widgets own their own position and hit-testing, so the layout is defined once.

- **First:** Label, Button, Toggle, Slider, Panel, and horizontal/vertical layout. Number settings use sliders, and choices use buttons that cycle through options.
- **When needed:** ListView (Library), scrolling panels, a text field (saving names), Dropdown.

File choosing uses in-app lists, which removes tkinter and its freezes. If the kit starts eating time, Dear ImGui is the fallback for development-only panels; its pyglet integration has to be checked first.

### 12.6 Never block the window

Training runs in a separate process. The window receives stats and episodes through a queue and only draws. Plots are drawn inside the app, so there are no matplotlib pop-ups that block it.

## 13. Settings and compatibility

- Every settings file has a `schema` number. Loaders upgrade old schemas or refuse them with a clear message.
- A model checkpoint stores its **observation profile and layout**, **action spec** and **context ranges**. Loading a model into incompatible settings is refused. Loading it with settings outside its trained ranges shows a warning.
- Settings that are safe to change during a run are marked as such (section 10.5). Everything else needs a new run.

## 14. Repository, tooling, storage

- **v1 legacy:** the old code, with its safety fixes, lives on the `legacy-main` branch and the `v1-legacy` tag, and was removed from `main`. The old `.h5` models belong to v1 and are not compatible with v2.
- **Git holds code, settings, sample tracks, car images and fonts only.** Runs, models and episode libraries live in the data folder and on the server, and are git-ignored.
- `pyproject.toml` with optional extras `[train]` (no TensorFlow pin, for the cloud) and `[app]`, plus a `dev` dependency group. Source in `src/sdc/`. uv manages the environment, and its universal `uv.lock` pins exact versions on every platform.
- Python: 3.11 for local development; the package supports 3.10–3.12.
- Dependencies: Keras 3, TensorFlow ≥ 2.16, numpy, numba, scipy (distance transform), Pillow, scikit-image (contours), Gymnasium, pyglet 2.1, websockets, platformdirs. Development only: pytest, ruff, Stable-Baselines3.
- ruff (lint + format), pytest, type hints, and `logging` instead of `print`.
- GitHub Actions runs lint and tests on every PR.
- Licence: v1 is non-commercial only. Decide before outside contributions if the robotics side might become commercial. Check the licence of every car image and font added.

## 15. Testing and performance

**Tests**
- Geometry: intersections, offsets, transforms.
- Track:
  - overlap and curvature validation on the smoothed curve
  - closing seam
  - progress at a hairpin (no jump between straights)
  - lap wrap-around
  - SDF sign inside and outside walls
- Footprint: extraction from sample PNGs, including a concave one; an explicit polygon overrides the PNG.
- Physics:
  - straight-line acceleration and steady turn radius
  - rear slip is exactly 0 in the grip model
  - the dynamic and kinematic models agree at low speed
  - a stability sweep over speed and steering with no blow-up
  - semi-implicit Euler versus RK4
  - steering rate limit and reverse
- LiDAR: sphere-traced distances against hand-computed cases.
- Rewards:
  - drift term is 0 with drift off, at low speed, in reverse and without progress
  - the cap holds
  - crash beats stalling for all allowed weights
- Environment:
  - Gymnasium `check_env` on the adapter
  - determinism with a fixed seed
  - terminated versus truncated
  - batched results equal N single runs
- Agents: a single update step on a tiny problem; DDQN solves a toy environment in CI-sized time; relabelling produces the expected rewards.
- Protocol: message round trips, version mismatch, resend after reconnect, duplicate rejection.

**Performance targets** (headless, laptop CPU, 16 cars, counted in transitions)
- Grip model: ≥ 20,000 transitions per second.
- Drift model (10 physics substeps per agent step): ≥ 5,000 transitions per second.
- A single car in the interactive app: ≥ 1,000 agent steps per second, far more than real time needs.
- Physics, collision and LiDAR inner loops are numba from the start. If a target is missed, profile and optimise before building further.

## 16. Path to a real robot (later)

1. Measure the real car (size, wheelbase, steering limit and rate, top speed) and write its car profile with an explicit footprint.
2. Measure the real LiDAR's scan rate and the system's latency, and set them in the sim.
3. Train with the **`hardware` observation profile** and domain randomisation over noise, latency, grip and mass around those values. No grip input and no map-relative features, so no localiser is needed on the robot.
   As built: `EnvSettings.randomise` draws per episode and per car the mass, grip, power and steering-speed factors, the LiDAR noise, extra action and observation delays, and a constant IMU offset (`imu_bias`: gyro and accelerometer read a little off zero, differently on each unit). The physics takes one parameter row per car, and the context carries the drawn mass (and grip in the `sim` profile). `experiments/hardening/sac_hardware.json` is the run.
4. Run the policy in a ROS 2 node: subscribe to `/scan` (LiDAR), the IMU and wheel odometry, publish Ackermann drive commands.
5. Hardware candidates: a 1:10 RC car, a 2D LiDAR (RPLIDAR class), a Raspberry Pi or Jetson. The policy is exported to ONNX or TFLite for the onboard computer.
6. Optionally validate in Gazebo or F1TENTH Gym before hardware, using the same interface.

## 17. Phases

Each phase is one or more PRs and leaves `main` working. Learning comes before the full interface, so the reward and observation design settles before UI is built around it.

| # | Phase | Done when |
|---|---|---|
| 0 | **Legacy freeze**: merge PR #1, fix the PC sleep call, the window close bug and the missing `websockets` requirement; tag `v1-legacy` | v1 runs and is tagged |
| 1 | **Foundations**: package skeleton, pyproject, lock file, ruff, pytest, CI, settings system, data folder, geometry | CI green, geometry tested |
| 2 | **World, headless**: track format, filled grid + SDF, progress, track generator + pool, car profiles with PNG footprints, grip model, sphere-traced LiDAR, reward terms, `BatchedEnv`, adapters, benchmark | `check_env` passes; grip performance target met |
| 3 | **Learning v1, headless**: `ddqn.py`, trainer with evaluation and checkpoints/resume, SB3 reference check, **minimal pyglet viewer** (track, cars, LiDAR, no menus) | DDQN learns laps on generated tracks it never trained on; within 90% of SB3 |
| 4 | **Interface core**: camera zoom/pan, DPI scaling, input routing, first widget set, bottom menu, Car panel, Drive mode, Rewards panel, local training from the UI | Can load a car, drive it by keyboard, and train and watch from the UI |
| 5 | **Track editor**: one-stroke drawing, validation, closing, undo, continue from end | Can draw a large valid track and train on it |
| 6 | **Drift**: dynamic model, drift toggle, handbrake, drift reward, `sac.py` | Drifting by hand feels right; SAC drifts when the drift weight is raised and drives cleanly at 0 |
| 7 | **Library**: recorder, run store, replay viewer, progress view, import run | Can watch best, progress and any kept episode |
| 8 | **Cloud**: throughput benchmark; offline worker + import (step A); then live via quick tunnel; then relay once the server is known | A Kaggle run imports cleanly; a live run streams and survives a reconnect |
| 9 | **Generalist**: context sampling, reward relabelling, staged curriculum | One SAC model drives several car profiles, drift on and off, and changes style with the reward weights |
| 10 | **Hardening for the real world**: `hardware` observation profile, domain randomisation over noise, latency and physics | Good evaluation with the hardware profile under randomisation |
| 11 | **Robotics bridge** (later) | Policy runs in a ROS 2 node in simulation |

DDQN stays as the first agent: it is simpler to get right, it proves the pipeline, and it continues the project's original idea. SAC becomes the main agent from Phase 6.

## 18. Open questions

- What does your server run (language, framework, hosting)? The relay route and the import/sync endpoint will be written to match. Needed by Phase 8.
- Which car images and fonts to start with, and their licences.

## 19. References

- van Hasselt, Guez, Silver. *Deep Reinforcement Learning with Double Q-learning*. 2015. arXiv:1509.06461
- Mnih et al. *Human-level control through deep reinforcement learning*. Nature, 2015
- Haarnoja et al. *Soft Actor-Critic*. 2018. arXiv:1801.01290
- Schaul et al. *Universal Value Function Approximators*. ICML 2015
- Abels et al. *Dynamic Weights in Multi-Objective Deep Reinforcement Learning*. ICML 2019
- Tobin et al. *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*. 2017
- Pardo et al. *Time Limits in Reinforcement Learning*. ICML 2018
- Hart. *Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of Implicit Surfaces*. 1996
- Pacejka. *Tire and Vehicle Dynamics* (the "magic formula" tyre model)
- ROS REP 103 (units and coordinate conventions); ROS map_server map format; Nav2 robot footprint
- Gymnasium API; Stable-Baselines3; CleanRL (single-file algorithm style); F1TENTH Gym
