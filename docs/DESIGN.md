# Self-Driving Car v2: Design

Status: agreed direction, not yet implemented.
This document is the reference for the v2 rewrite. When the code and this document disagree, fix one of them in the same PR.

---

## 1. Goals

1. **One generalist driver.** A single trained model that drives any car profile, with drift physics on or off and any mix of reward weights, without retraining. The settings are inputs to the model, not switches between models (section 8).
2. **Robotics-ready simulation.** Metric units, an occupancy-grid map, a simulated 2D LiDAR and car physics that match how real robot cars are modelled, so the same policy can later run on a real RC car through ROS 2.
3. **A real tool, not a script.** Draw tracks by hand with zoom and pan, customise cars from a PNG, tune rewards with sliders, train locally or on a cloud GPU, and browse a library of recorded episodes.
4. **Readable and maintainable.** Each learning algorithm is one self-contained file. The simulation has no graphics code and is covered by tests.

## 2. Principles

- **The simulation knows nothing about drawing.** `sim/` is plain Python and numpy. The window reads sim state and draws it. Training runs without a window.
- **Simulated time, never wall-clock time.** The sim advances in fixed steps. A slow computer means slower training, never different physics.
- **Settings are data.** Car, physics, sensors, rewards and training settings are versioned files. Every run stores the exact settings it used.
- **Standard interfaces.** The environment follows the Gymnasium API, so any RL library can be used against it, including as a correctness check (section 9.5).
- **SI units and ROS conventions.** Metres, seconds, radians. x forward, y left, angles counter-clockwise (ROS REP 103).
- **No pickle, no eval.** Files are JSON, PNG and `.npz`, and nothing loaded from a file can run code.

## 3. Architecture

```
            ┌──────────────── ui/ (pyglet) ─────────────────┐
 mouse/kbd ─►  window · camera · bottom menu · track editor │
            │  views draw sim state; never modify physics   │
            └───────────────┬───────────────────────────────┘
                            │ reads state / sends commands
 ┌───────────── sim/ (pure python + numpy) ─────────────┐
 │ track (grid + centre line) · car (profile, footprint, │
 │ physics) · lidar · rewards · DrivingEnv (Gymnasium)   │
 │ VectorEnv (many cars at once)                         │
 └───────────────┬───────────────────────────────────────┘
                 │ obs, reward, terminated, truncated
 ┌───────────────▼──────────────┐     ┌──────── cloud/ ─────────┐
 │ agents/ddqn.py · agents/sac.py│◄───►│ worker.py on Kaggle etc. │
 │ training/trainer.py           │     │ protocol · relay/tunnel  │
 └───────────────┬──────────────┘     └──────────────────────────┘
                 │ episodes, checkpoints
         library/ (run store, replay)
```

### Package layout

```
src/sdc/
  __main__.py          python -m sdc  (app)   |  python -m sdc train ... (headless)
  settings.py          dataclasses for every settings file + load/save + schema versions
  geometry.py          Vec2, transforms, polylines, offsets, intersections
  sim/
    track.py           Track: centre line, widths, grid, distance field, checkpoints, progress
    track_gen.py       random track generator
    car_profile.py     CarProfile + footprint extraction from PNG
    physics.py         KinematicModel, DynamicModel (tyres, drift), blending
    lidar.py           ray casting on the grid
    rewards.py         reward terms and weights
    env.py             DrivingEnv (Gymnasium), observation builder, context sampling
    vector_env.py      N cars on one track, batched
  agents/
    base.py            Agent protocol (act, observe, learn, save, load) — interface only
    ddqn.py            Double DQN, one self-contained file
    sac.py             Soft Actor-Critic, one self-contained file
  training/
    trainer.py         training loop, evaluation, checkpoints, resume
    demos.py           recording human drives as demonstrations
  library/
    store.py           runs, episodes, checkpoints on disk
    recorder.py        captures episodes from the env
  cloud/
    protocol.py        message types, versions
    client.py          laptop side (session, tunnel/relay, receive stream)
    worker.py          single-file bootstrap that runs in the cloud
  ui/
    app.py             SimulatorWindow (pyglet.window.Window)
    camera.py          world↔screen transform, zoom, pan, follow
    scaling.py         DPI / UI scale
    widgets.py         Button, Toggle, Slider, NumberField, Dropdown, ListView, Panel, layout
    menu.py            bottom menu bar and its panels
    editor.py          one-stroke track drawing
    views.py           TrackView, CarView, LidarView, HUD
assets/
  cars/<name>/car.png + car.json
  tracks/*.track.json (+ .png grid cache)
tests/
docs/
```

Runs, models and episodes live in a data folder outside git (section 14).

## 4. World and units

| Thing | Representation |
|---|---|
| Length | metres |
| Time | seconds |
| Angles | radians internally, degrees in the UI |
| Frame | x forward, y left, yaw counter-clockwise from +x |
| Map | occupancy grid, default 0.05 m per cell (ROS default) |
| Default car scale | 1:10 RC car (similar size to F1TENTH) so sim numbers transfer to hardware |

The screen never defines the world. A track is the same size in metres on every monitor; only the camera changes (section 12).

## 5. Track

### 5.1 Format

`*.track.json`:

```json
{
  "schema": 1,
  "name": "hairpins",
  "closed": true,
  "centerline": [[x, y], ...],
  "width": [w0, w1, ...],
  "resolution": 0.05,
  "start": {"index": 0, "direction": 1}
}
```

The centre line is the source of truth. The occupancy grid and the distance field are derived from it and cached as files next to it.

### 5.2 Derived data

- **Walls**: the centre line offset by ±width/2 on each side.
- **Occupancy grid**: walls rasterised into the grid.
- **Distance field**: distance from every free cell to the nearest wall, computed once with a Euclidean distance transform. It makes collision checks and some reward terms a single array lookup.
- **Checkpoint gates**: across the track every N metres, generated automatically.
- **Progress**: the car's position projected onto the centre line, as metres from the start. Reward uses the change in progress.

### 5.3 Drawing a track with one stroke

1. Hold the left mouse button and draw. The stroke is the centre line.
2. Points are resampled to even spacing and smoothed (Catmull-Rom).
3. Both walls are previewed live at the current width. The scroll wheel while drawing changes the width from that point on.
4. Every new point is validated:
   - **No overlap:** the point must stay at least `width_here/2 + width_there/2 + margin` away from every earlier, non-neighbouring part of the stroke.
   - **No knots:** the curvature radius must stay above half the local width, or the inner wall would fold.
   - A failing point is refused and the preview turns red. Drawing continues once the cursor is back in a valid spot.
5. Ending the stroke near the start snaps it closed into a loop. Open tracks (start to finish) are allowed too.
6. The camera pans automatically when the cursor is near the window edge while drawing, so tracks can be larger than the screen.
7. Undo/redo works per stroke segment.

### 5.4 Random tracks

`track_gen.py` makes closed tracks from random control points around a circle, smoothed, with random widths, then validated with the same rules as hand drawing. Training mixes generated and hand-drawn tracks (section 9.7).

## 6. Car

### 6.1 Car profile

`assets/cars/<name>/car.json` next to `car.png`:

```json
{
  "schema": 1,
  "name": "rc-red",
  "image": "car.png",
  "length": 0.55,
  "width": 0.30,
  "wheelbase": 0.33,
  "cg_to_front": 0.16,
  "mass": 3.5,
  "yaw_inertia": 0.05,
  "max_steer_deg": 24,
  "max_speed": 8.0,
  "max_accel": 6.0,
  "max_brake": 9.0,
  "tyre": {"mu": 1.0, "B": 7.0, "C": 1.6, "rear_grip_handbrake": 0.35},
  "footprint": "auto"
}
```

Changing `length` and `width` scales the image. Wheelbase, centre of gravity and inertia scale with size unless set explicitly.

### 6.2 Collision shape follows the car image

The car does **not** collide as a rectangle. Its collision shape follows the drawn car:

1. Read the PNG's alpha channel and threshold it (default alpha > 50%, adjustable).
2. Trace the outer contour of the opaque pixels (marching squares).
3. Simplify it to about 8–24 vertices (Douglas-Peucker), keeping concave parts such as the gap between a wing and the body. It is not a convex hull.
4. Scale it to the profile's length and width, centred on the car's reference point.
5. Save the result as the car's **footprint polygon** in the profile cache.

The Car panel draws the footprint over the image so the match can be checked. Soft shadows or glows in a PNG show up straight away and can be fixed by raising the threshold. Robotics navigation uses the same idea (the "footprint" in ROS Nav2), so it carries to the real car.

**Collision test** every physics step: rotate and translate the footprint, sample points along its edges (spacing ≤ grid resolution) and look them up in the distance field. Any sample inside a wall is a crash. This is exact to grid resolution and costs a few hundred array lookups.

### 6.3 Physics

Two models share one interface `step(state, controls, dt) -> state`:

**Grip model (drift off): kinematic bicycle.** The tyres never slide. Stable and simple.

**Drift model (drift on): dynamic bicycle.**
- State: position x, y; yaw ψ; body velocities vx (forward), vy (sideways); yaw rate r; steering δ.
- Slip angles: front `αf = δ − atan2(vy + lf·r, vx)`, rear `αr = −atan2(vy − lr·r, vx)`.
- Lateral tyre force from a simplified Pacejka curve `F = μ·N·sin(C·atan(B·α))`. It grows with slip, peaks and then falls, which is what lets the rear break loose.
- Longitudinal force from throttle and brake. The combined force per tyre is limited to `μ·N` (friction circle), so braking or accelerating in a turn reduces grip.
- Handbrake: rear grip scaled by `rear_grip_handbrake` and rear wheels locked, to start a slide on purpose.
- Below about 1 m/s the dynamic model is numerically unstable, so it blends smoothly into the kinematic model, as F1TENTH's simulator does.

**Timing:** physics substeps at 200 Hz; the agent acts at 20 Hz and its controls are held in between. Both rates are settings.

**Drift toggle:** "drift off" selects the grip model and disables the handbrake. "Drift on" selects the dynamic model. The toggle is also an input to the model (section 8), so one model handles both.

## 7. Sensors, observation, actions

### 7.1 LiDAR

- 2D, field of view 270° by default, **fixed 32 beams** (the beam count is part of the model's input shape and does not change with the car).
- Range 10 m, Gaussian noise 1% of distance, optional beam dropout.
- Ray casting walks the grid with DDA, vectorised over beams and cars with numpy.
- Mounted at a configurable point on the car (default: front centre).

### 7.2 Observation

All values scaled to roughly [-1, 1]:

| Group | Values |
|---|---|
| LiDAR | 32 distances ÷ range |
| Motion | forward speed, sideways speed, yaw rate, current steering, last throttle/brake |
| Track | heading error to the centre line, offset from the centre line (from the progress projection) |
| **Context** | car length, width, mass, grip, max speed, drift on/off, and every reward weight (section 8) |

Track information comes from the map and the robot's position. A real robot gets it from localisation on a known map, so it stays realistic.

### 7.3 Actions

One action format for every setting, so one model fits all:

- **Continuous (SAC):** steering ∈ [-1, 1], throttle/brake ∈ [-1, 1], handbrake ∈ [0, 1].
- **Discrete (DDQN):** 3 steering × 3 throttle (accelerate, coast, brake) × 2 handbrake = 18 actions.

With drift off, the handbrake simply acts as a brake. The format never changes.

## 8. One model for all settings

The model is a **conditioned policy**: the settings are part of its input (the context in 7.2). In training, every episode samples a fresh context:

- car size, mass, grip and top speed from ranges around the available profiles (domain randomisation)
- drift on or off
- reward weights, including the drift weight, from ranges

So the model learns "given this car, this physics and these priorities, drive like this". Afterwards you set the context and the same model behaves accordingly: raise the drift weight and it drifts more, lower it and it drives cleanly. No retraining or switching. Related research: universal value function approximators (Schaul et al., 2015), reward-weight-conditioned multi-objective RL (Abels et al., 2019), and domain randomisation (Tobin et al., 2017).

What this does and does not give:

- It generalises **within the ranges it was trained on**. A car twice as big as anything seen in training is a guess. The training ranges are settings, and the UI warns when a setting is outside them.
- Adding a new kind of setting later changes the input size. That needs a new model, but it can start from the old one's weights (fine-tuning) instead of from scratch.
- A generalist needs much more training than a specialist. This is where the cloud GPU and many cars at once (section 9.6) are needed.

## 9. Learning

### 9.1 Rewards

Per agent step:

```
r =  w_progress · Δprogress
   + w_speed    · v_forward / v_max
   − w_time
   − w_crash    · crashed
   + w_drift    · drift_term
```

All weights are settings and, during generalist training, part of the context.

### 9.2 Drift reward without reward hacking

A naive "reward sliding" gets exploited: the agent learns to spin on the spot forever. The drift term is built so that cannot pay:

```
β          = slip angle = atan2(vy, vx)
controlled = clip((|β| − β_min) / (β_max − β_min), 0, 1)    β_min≈10°, β_max≈40°
drift_term = controlled · max(v_forward, 0) / v_max · [Δprogress > 0]
```

- Paid only while making forward progress, scaled by forward speed.
- Only a controlled slide counts. |β| above ~60° is a spin: no bonus, and the episode ends as a crash.
- `w_drift` is capped so that drifting can never pay more than driving the same distance cleanly at full progress weight plus a set margin.

### 9.3 Episode end: terminated versus truncated

- **Terminated** (true end): crash, spin, finished an open track.
- **Truncated** (cut short): time limit, or no progress for N seconds.

The learning target bootstraps from the next state on truncation and does not on termination. The legacy code treated timeouts as crashes, which taught the agent that stalls were fatal.

### 9.4 Agents: one file each

Each algorithm is a single readable file containing its settings, network, replay buffer, agent and the update step, with the paper's equations as comments next to the code. `agents/base.py` holds only the shared interface. Backend: **Keras 3 on TensorFlow** (2.16 or newer), training steps compiled with `tf.function`, never `.predict()`/`.fit()` per step.

**`ddqn.py`: Double DQN (van Hasselt et al., 2015)**
- Target (paper eq. 4): `y = r + γ · Q_target(s', argmax_a Q_online(s', a)) · (1 − terminated)`.
- Hard target copy every 2,000 steps (setting).
- ε falls linearly from 1.0 to 0.01 over a set number of steps; evaluation uses ε = 0.001, as in the paper's tuned version.
- Huber loss, Adam, gradient clipping, learning starts after a warm-up, one update every 4 env steps, batch size 64.
- Replay buffer in float32, sampled without replacement per batch, stores `terminated` separately from `truncated`.
- Network: MLP 256-256 with layer normalisation, ReLU.
- Role: the first agent, to prove the whole pipeline, and a baseline.

**`sac.py`: Soft Actor-Critic (Haarnoja et al., 2018)**
- Continuous steering, throttle and handbrake, twin critics, automatic entropy tuning.
- Role: the main generalist driver, and the one expected to learn real drifting.

### 9.5 Checking our agents

Because `DrivingEnv` is a standard Gymnasium environment, Stable-Baselines3 can train on it as a reference. If its DQN or SAC learns and ours does not, the bug is ours. This is a test tool only (it uses PyTorch) and is not part of the app.

### 9.6 Many cars at once

`VectorEnv` runs N cars (default 16) on the same track. Cars do not collide with each other and each runs its own episode. The policy decides for all cars in one batch, which is where a GPU starts to pay off. In the viewer they appear as a swarm, with the focused car highlighted.

### 9.7 Training practice

- **Evaluation:** every N steps, run test episodes with near-zero randomness on fixed tracks. "Best model" is chosen by evaluation score, not by lucky training episodes (as the paper does).
- **Many tracks:** random start points, both directions, a mix of generated and hand-drawn tracks, so the agent learns to drive instead of memorising one track.
- **Curriculum:** start with wide, gentle tracks and the grip model; widen the context ranges as evaluation improves.
- **Demonstrations:** drives recorded in Drive mode can be loaded into the replay buffer before training starts.
- **Checkpoints and resume:** model weights, optimiser state, ε, step counters, settings and random-number state. A stopped session resumes where it left off. Essential on Kaggle, where sessions are time-limited.
- **Reproducibility:** every run has a seed.

## 10. Cloud training

### 10.1 User flow

1. In **Train ▸ Run on: Cloud**, click **Start cloud session**.
2. The app shows one line to paste into a Kaggle or Colab cell (or any terminal with Python and internet):
   ```
   !curl -sL https://raw.githubusercontent.com/<owner>/<repo>/<version>/src/sdc/cloud/worker.py -o worker.py && python worker.py --connect <url> --code <join-code>
   ```
3. The worker installs itself, connects, receives the settings and starts training. Episodes, stats and checkpoints stream back to the app and into the library.

### 10.2 Why not just "open a port on the laptop"

Inbound connections to a laptop usually fail: home routers (NAT), carrier-grade NAT on mobile networks, firewalls on company networks, and an IP address that changes. An open, unencrypted port is also a security risk. So the laptop's local port is exposed through one of these, chosen in settings:

| Mode | How | Needs |
|---|---|---|
| **Relay** (default when configured) | Laptop and worker both connect **outwards** to `wss://<your-server>/relay/<session>`. The server forwards messages. Works on any network. | The relay route on your server |
| **Quick tunnel** | The app starts a Cloudflare quick tunnel (`cloudflared`) to its local port and puts the public `wss://` URL into the command. | Nothing; free, no account. No uptime guarantee. |
| **Direct** | Worker connects straight to the laptop's IP and port. | Port forwarding, a LAN or a VPN such as Tailscale |

From your side it stays the idea you described: click Cloud, copy one line, run it in the cloud.

### 10.3 The worker file

`worker.py` is a single file that uses only the standard library until it has installed everything else:

1. Checks the Python version (3.10–3.12).
2. Installs the exact package version given in the command, pinned to the same release tag as the laptop app (`pip install "sdc[train] @ git+https://github.com/<owner>/<repo>@<version>"`). Re-running it is safe.
3. Detects the GPU and enables memory growth. Falls back to the CPU with a warning.
4. Detects the platform (Kaggle, Colab, generic) for its working folder.
5. Connects with the join code, checks that the **protocol version** matches the app's, then trains.
6. Reconnects with backoff if the link drops. **Training never waits on the network**: episodes queue in memory and on disk and are sent when the link is back. If the laptop sleeps, training continues and the app catches up when it reconnects.
7. Saves checkpoints locally (for example `/kaggle/working`) as well as streaming them.

### 10.4 Protocol

JSON messages over WebSocket with TLS. Binary payloads (checkpoints, episode batches) as compressed `.npz` chunks.

| Direction | Message |
|---|---|
| worker → app | `hello` (protocol version, package version, GPU, platform) |
| app → worker | `start` (full settings, optional checkpoint to resume from) |
| worker → app | `stats` (every few seconds), `episodes` (batches), `checkpoint`, `eval` |
| app → worker | `pause`, `resume`, `stop`, `update_settings` (only settings that are safe to change mid-run) |

### 10.5 Security

- The join code is a random 128-bit token, valid for one session, and expires after 24 hours or when the session stops.
- **The worker accepts settings, never code**, and the app accepts data, never code. No pickle anywhere. Keras models load with safe mode on.
- The relay route needs its own long-lived token on the laptop side, stored in a local `.env` (git-ignored), and enforces size and rate limits.
- `worker.py` is downloaded from your own repo, pinned to a release tag, never from a moving branch.

## 11. Episode library

### 11.1 Storage layout

```
<data>/runs/<run-id>/
  run.json             settings, versions, seed, start time, platform
  stats.jsonl          one line per episode: score, length, end reason, ε, context
  episodes/<n>.npz     full trajectories (kept episodes only)
  checkpoints/<step>/  model weights + training state
  eval.jsonl           evaluation results
```

Each kept trajectory stores per step: time, x, y, yaw, vx, vy, yaw rate, steering, throttle, handbrake and each reward term. States are stored, not only actions, so replays never depend on re-simulating with exactly the same code.

### 11.2 What is kept

- The summary of every episode.
- Full trajectories for every new best, every Nth episode and the last K.
- Checkpoints at intervals, plus the best by evaluation.

### 11.3 Viewing

**Library** panel: list runs with their car, drift mode and reward weights; watch the best episode, watch progress through training (episodes 100, 500, 1,000…), play the live stream, or overlay several episodes as ghost cars.

## 12. Interface

### 12.1 Window and camera

- A resizable `pyglet.window.Window` subclass with one `Batch` and ordered `Group`s: map, track, cars, sensors, overlays, UI.
- **Zoom:** mouse wheel, centred on the cursor, from about 0.1× to 20×.
- **Pan:** right- or middle-drag, or Space + left-drag. Trackpad two-finger scroll pans; pinch or Ctrl + scroll zooms.
- **F** fits the whole track, **C** toggles following the focused car.
- Edge auto-pan while drawing (5.3).

### 12.2 Consistent on every screen

- The world is in metres and the camera decides the scale, so a track looks the same on a laptop and a big monitor; only the visible area changes.
- UI sizes are written in logical points and multiplied by a UI scale. The UI scale comes from the display's DPI and pixel ratio, as reported by pyglet. Upgrade to pyglet 2.1, which improves high-DPI handling; check the details in Phase 3.
- A **UI scale** setting (75%–200%) overrides the automatic value.
- Layout is anchored (bottom bar, top-right HUD) and recalculated on resize, with a minimum window size.
- Fonts are bundled with the app, so text looks the same on every machine.

### 12.3 Bottom menu

```
┌──────────────────────────────────────────────────────────────┐
│                                              ┌─────────────┐ │
│              track and car view              │ Ep 412      │ │
│              (zoom, pan, follow car)         │ Score 38.2  │ │
│                                              │ Best 51.0   │ │
│                                              │ ε 0.08      │ │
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
| **Track** | Draw new, width, load, save, clear, generate random, undo/redo |
| **Car** | Pick profile, swap image, size, footprint preview and threshold, drift on/off, physics settings |
| **Train** | Start/pause, local or cloud, speed (1×, 4×, max), agent, number of cars, settings |
| **Rewards** | One slider per weight, the drift band, a live breakdown of the current reward |
| **Library** | Runs, episodes, watch best, watch stream, progress view, ghost overlay |
| **Drive** | Drive with the keyboard, record as demonstration |

Behaviour: one panel open at a time; Esc or a click outside closes it; each menu has a shortcut (1–6); panels scroll when they do not fit.

### 12.4 Widget kit

A small kit on pyglet shapes and labels in `ui/widgets.py`: Button, Toggle, Slider, NumberField, Dropdown, ListView, Panel, plus horizontal and vertical layout and hit-testing. Widgets own their own position and hit-test, so the layout is defined once. File choosing is done with in-app lists, which removes tkinter and its freezes. Dear ImGui was considered and rejected: it is quicker to build with but looks like a developer tool, and its Python/pyglet bindings are less actively maintained.

### 12.5 Never block the window

Training runs in a separate process. The window receives stats and episodes through a queue and only draws. Plots are drawn inside the app, so there are no matplotlib pop-ups that block it.

## 13. Settings and compatibility

- Every settings file has a `schema` number. Loaders upgrade old schemas or refuse them with a clear message.
- A model checkpoint stores its **observation spec** (beam count, observation layout), **action spec** and **context ranges**. Loading a model into incompatible settings is refused; loading it with settings outside its trained ranges shows a warning.
- Settings that are safe to change during a run (reward weights in the context, viewer options) are marked as such. Everything else needs a new run.

## 14. Repository, tooling, storage

- **v1 legacy:** the current code gets its safety fixes, is tagged `v1-legacy` and stays runnable at that tag. The old `.h5` models belong to v1 and are not compatible with v2.
- **Git holds code, settings, sample tracks and car images only.** Runs, models and episode libraries live in the data folder and on the server, and are git-ignored.
- `pyproject.toml` with optional extras (`[train]`, `[dev]`), source in `src/sdc/`.
- ruff (lint + format), pytest, type hints, and `logging` instead of `print`.
- GitHub Actions runs lint and tests on every PR.
- Pinned versions: Python 3.11, Keras 3, TensorFlow ≥ 2.16, pyglet 2.1, numpy, scipy (distance transform), Gymnasium, websockets.
- Licence: v1 is non-commercial only. Decide before outside contributions if the robotics side might become commercial. Check the licence of every car image added.

## 15. Testing and performance

**Tests**
- Geometry: intersections, offsets, transforms.
- Track: overlap and curvature validation, progress projection, grid and distance field.
- Footprint: extraction from sample PNGs, including a concave one.
- Physics: straight-line acceleration, steady turn radius, energy sanity, no slide with drift off, the dynamic and kinematic models agreeing at low speed.
- LiDAR: distances against hand-computed cases.
- Environment: Gymnasium's `check_env`, determinism with a fixed seed, terminated versus truncated.
- Agents: a single learning step on a tiny problem; DDQN solving a toy environment in CI-sized time.
- Protocol: message round trips and version mismatch.

**Performance targets** (single car, headless, laptop CPU)
- Grip model: ≥ 2,000 agent steps per second.
- Drift model (10 physics substeps per agent step): ≥ 1,000 agent steps per second.
- If a target is missed, optimise (vectorise, then numba) before building further.

## 16. Path to a real robot (later)

1. Measure the real car (size, wheelbase, steering limit, top speed) and create its car profile.
2. Train with domain randomisation over noise, latency, grip and mass around those values.
3. Run the policy in a ROS 2 node: subscribe to `/scan` (LiDAR) and odometry, publish Ackermann drive commands.
4. Hardware candidates: a 1:10 RC car, a 2D LiDAR (RPLIDAR class), a Raspberry Pi or Jetson.
5. Optionally validate in Gazebo or F1TENTH Gym before hardware, using the same interface.

## 17. Phases

Each phase is one or more PRs and leaves `main` working.

| # | Phase | Done when |
|---|---|---|
| 0 | **Legacy freeze**: merge PR #1, fix the PC sleep call, the window close bug and the missing `websockets` requirement; tag `v1-legacy` | v1 runs and is tagged |
| 1 | **Foundations**: package skeleton, pyproject, ruff, pytest, CI, settings system, geometry | CI green, geometry tested |
| 2 | **World**: track format and derived data, car profiles with PNG footprints, grip model, LiDAR, rewards, `DrivingEnv`, `VectorEnv`, benchmark | `check_env` passes, performance target met |
| 3 | **Interface**: window, camera zoom/pan, DPI scaling, widget kit, bottom menu, one-stroke track editor, Car panel, Drive mode | Can draw a large track, load a car and drive it by keyboard |
| 4 | **Learning v1**: `ddqn.py`, reward settings, context conditioning, evaluation, checkpoints/resume, local training from the UI, demonstrations, Stable-Baselines3 reference check | DDQN learns laps on several tracks; matches the reference |
| 5 | **Library**: recorder, run store, replay viewer, progress view, ghosts | Can watch best, progress and live stream |
| 6 | **Cloud**: protocol, `worker.py`, quick tunnel mode, relay route for your server | A Kaggle run streams to the app and survives a reconnect |
| 7 | **Drift**: dynamic model, drift toggle, handbrake, drift reward | Drifting by hand feels right; DDQN drifts when the weight is raised |
| 8 | **Generalist**: `sac.py`, randomised context, curriculum | One SAC model drives several car profiles, drift on/off, and changes style with the reward weights |
| 9 | **Generalisation**: random track generator, multi-track training, domain randomisation | Good evaluation scores on tracks never seen in training |
| 10 | **Robotics bridge** (later) | Policy runs in a ROS 2 node in simulation |

## 18. Open questions

- What does your server run (language, framework, hosting)? The relay route and episode storage endpoint will be written to match.
- Which car images to start with, and their licences.

## 19. References

- van Hasselt, Guez, Silver. *Deep Reinforcement Learning with Double Q-learning*. 2015. arXiv:1509.06461
- Mnih et al. *Human-level control through deep reinforcement learning*. Nature, 2015
- Haarnoja et al. *Soft Actor-Critic*. 2018. arXiv:1801.01290
- Schaul et al. *Universal Value Function Approximators*. ICML 2015
- Abels et al. *Dynamic Weights in Multi-Objective Deep Reinforcement Learning*. ICML 2019
- Tobin et al. *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*. 2017
- Pardo et al. *Time Limits in Reinforcement Learning*. ICML 2018
- Pacejka. *Tire and Vehicle Dynamics* (the "magic formula" tyre model)
- ROS REP 103 (units and coordinate conventions); ROS map_server map format; Nav2 robot footprint
- Gymnasium API; Stable-Baselines3; CleanRL (single-file algorithm style); F1TENTH Gym
