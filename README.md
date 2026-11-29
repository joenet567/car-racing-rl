# car_racing: reinforcement-learning circuit racing

A top-down racing car you can tune like a real one (power, mass, drag, downforce,
tyre grip). It comes with three circuits, a Gymnasium environment, a PPO training
pipeline (stable-baselines3) and a pygame viewer with a live telemetry panel.
Every physical and training number lives in one file, `config.yaml`, and every
entry in that file is also a command-line flag.

**No trained model ships with the project.** You train it on your own machine
(see [Training](#11-training)). Until then, `watch` and `evaluate` fall back to
a scripted pure-pursuit driver, and `manual_drive` needs no model at all, so
the whole pipeline can be tried before any training.

Contents:
[Setup](#2-setup) ·
[Quick start](#3-quick-start) ·
[Changing the physics](#4-changing-the-physics) ·
[Episodes, laps and reward](#5-episodes-laps-and-reward) ·
[Observation](#6-observation) ·
[Actions](#7-action-space) ·
[Physics model](#8-physics-model) ·
[Tracks](#9-tracks) ·
[Why the defaults](#10-why-the-defaults-are-what-they-are) ·
[Training](#11-training) ·
[Watching and evaluating](#12-watching-and-evaluating) ·
[Layout](#13-layout) ·
[Troubleshooting](#14-troubleshooting)

---

## 1. What it is

* **Physics** (`physics/car.py`): a kinematic bicycle model inside a friction
  circle. Power-limited engine with a traction cap, brakes, rolling resistance,
  aero drag, and downforce that raises grip with speed. Two ways to share grip
  between cornering and braking or accelerating. A lagged yaw rate that is
  clamped back inside the circle. RK4 integration at 60 Hz with 2 substeps,
  about 33,000-36,000 steps/s on one core. [Details](#8-physics-model).
* **Tracks** (`env/track.py`, `tracks/*.json`): closed circuits built from coarse
  JSON waypoints and smoothed by a centripetal Catmull-Rom spline. Three ship:
  oval, chicane and grand_prix. Adding one is a JSON file. [Details](#9-tracks).
* **Environment** (`env/car_env.py`): `CarRacingEnv`, a standard `gymnasium.Env`,
  registered as `CarRacing-Circuit-v0`. Its observation is a 180° lidar fan plus
  seven state features. It has a continuous `[steer, throttle, brake]` action,
  laps timed from the start/finish line with ordered checkpoints, an untimed
  out-lap after a random spawn, an off-track termination and a parking guard.
* **Training** (`training/train.py`): PPO with `SubprocVecEnv` workers,
  `VecNormalize`, periodic checkpoints, a best model chosen by evaluation, and a
  `racing/*` group of TensorBoard metrics. Optional domain randomisation over
  the car's physics and the track. Resuming a run keeps its normalisation
  statistics.
* **Evaluation** (`training/evaluate.py`): headless races with a per-episode
  table, JSON output, `--sweep` over any config value, and `--baseline` to
  compare physics setups with no model.
* **Viewer** (`viz/`): drive it yourself with the keyboard, with `config.yaml`
  hot-reloaded while you drive. You can also watch a policy (or the baseline)
  race, with a telemetry sidebar showing speed, inputs, a live lap delta, a
  g-g friction-circle plot, the physics in effect and a speed trace. It can
  record to mp4 or PNG frames.
* **Checks**: `scripts/test_env.py`, an 8-check smoke test, and
  `scripts/plot_track.py` for track previews.

---

## 2. Setup

Requires Python 3.10+ (developed on 3.11.3, Windows 11). The modules import each
other as the `car_racing` package, so this repository must be checked out into a
folder named `car_racing` (with an underscore, not the repository name
`car-racing-rl`). Run every command from the **parent** of that folder. This
README calls that parent folder the "repository root".

```powershell
mkdir car_racing_project; cd car_racing_project
git clone https://github.com/joenet567/car-racing-rl car_racing   # the target folder name matters
python -m venv .venv
.venv\Scripts\Activate.ps1           # Linux/macOS: source .venv/bin/activate
pip install -r car_racing/requirements.txt
```

* **torch:** `pip` installs the CPU-only build on Windows. That is the right
  choice here: a small MLP policy trains at least as fast on the CPU, and
  `training.device` defaults to `cpu`. For a CUDA build, install torch from the
  PyTorch index **before** the requirements, choosing the CUDA version for your
  driver (see pytorch.org), e.g.
  `pip install torch --index-url https://download.pytorch.org/whl/cu124`.
* **Optional:** `pip install imageio imageio-ffmpeg` makes `watch --record`
  write an mp4 instead of a folder of PNGs.
* Check the install: `python car_racing/scripts/test_env.py` should end with
  `8/8 checks passed`.

---

## 3. Quick start

All from the repo root (the parent of the `car_racing/` folder, see
[Setup](#2-setup)), in this order.

**1. Drive it yourself.** This is the physics sanity check, and it needs no RL at all.

```bash
python -m car_racing.viz.manual_drive                      # oval, config.yaml as written
python -m car_racing.viz.manual_drive --track grand_prix --bhp 600
```

Controls: `W`/Up throttle, `S`/Down brake, `A`/`D` or Left/Right steer,
`Space` full brake, `R` reset to the line, `Tab` next track, `L` lidar,
`C` chase camera, `P` pause, `Esc`/`Q` quit. Keys ramp in and out like
pedals rather than switching on and off. Save `config.yaml` while it runs and
the new `car.*` / `sim.*` values apply immediately (see
[hot reload](#hot-reload-in-manual-driving)).

**2. Smoke-test the environment.**

```bash
python car_racing/scripts/test_env.py            # about 10 s; --quick for a faster pass
```

**3. Compare physics setups with no model.** The scripted pure-pursuit driver
races the actual env:

```bash
python -m car_racing.training.evaluate --baseline --track oval --episodes 3
python -m car_racing.training.evaluate --baseline --sweep bhp=200,400,800 --track oval
python -m car_racing.viz.watch --baseline --track chicane          # the same driver, on screen
```

**4. Train.** No model ships, so this step is yours. Read [Training](#11-training) first.

```bash
python -m car_racing.training.train --dry-run          # builds everything, trains nothing, saves nothing
python -m car_racing.training.train                    # oval, 3M steps, 8 workers (config.yaml)
tensorboard --logdir car_racing/training/tb            # in a second terminal
```

**5. Watch it race.** This picks the run's best model automatically.

```bash
python -m car_racing.viz.watch --episodes 3
```

**6. Evaluate it.**

```bash
python -m car_racing.training.evaluate --model car_racing/training/models/ppo_racer_best/best_model.zip --episodes 10
```

---

## 4. Changing the physics

### Three ways to set a value

`config.yaml` is the single source of truth. Every script builds its argument
parser from it, so every leaf is a flag on every entry point:

```bash
--bhp 600                 # bare leaf name
--car.bhp 600             # full dotted path
--set car.bhp=600         # --set KEY=VALUE, repeatable; KEY may be a leaf or a dotted path
```

* **Leaf resolution: the shallowest path wins.** `bhp` exists as `car.bhp` and as
  `training.domain_randomization.params.bhp`. `--bhp` means `car.bhp`, and the
  randomisation range is reachable only as
  `--training.domain_randomization.params.bhp "[300, 600]"`. A tie at the same
  depth is ambiguous, and the dotted path is then required. None exists in the
  shipped config. Some leaf names are less obvious than they look:
  `--name` is `track.name`, `--width` is the **render window** width (a track's
  width lives in its JSON file), `--progress` is `env.reward.progress` and
  `--enabled` is `training.domain_randomization.enabled`.
* **Types follow the default value.** Booleans accept `true/false/1/0/yes/no/on/off`.
  Integers accept `3e6`. Lists accept JSON (`"[3, 15]"`) or `3,15`.
* **Precedence:** config file < `--set` < explicit flags. `--config other.yaml`
  replaces `config.yaml` wholesale, so copy the whole file and edit the copy.
* Config flags use underscores (`--max_episode_steps`). A script's own flags use
  hyphens (`--dry-run`, `--max-steps`, `--no-display`).
* The trainer's banner and `watch`/`manual_drive` print the overrides in effect
  (`car.bhp: 400.0 -> 600.0`).

### Hot reload in manual driving

`manual_drive` polls `config.yaml` every 0.5 s. On save it applies every `car.*`
value and `sim.dt`, `sim.substeps`, `sim.integrator` and `sim.grip_allocation`
to the live car, keeping its position and speed. It prints what changed, for
example `[config] reloaded config.yaml: bhp: 400 -> 600`. Invalid `sim` values
are rejected one by one (`sim.integrator: 'RK5' rejected (rk4 | euler), kept rk4`),
and a YAML syntax error keeps the last good config. **Command-line overrides are
re-applied on every reload**, so a key you set on the command line stays pinned
and editing it in the file does nothing. `env.*`, `track.*` and `render.*` need a
restart. Changed parameters turn yellow in the panel's PHYSICS IN EFFECT block.

### Car parameters (`car.*`)

Ranges are the ones given in `config.yaml`'s comments.

| key | default | unit | meaning | realistic range |
|---|---|---|---|---|
| `mass` | 1150 | kg | total mass incl. driver and fuel | 700 (F1), 1000 (light sports), 1600 (saloon) |
| `bhp` | 400 | bhp | crank power; `F_engine = P·η / v` | 100 (city), 300 (hot hatch), 700 (supercar), 1000 (F1) |
| `max_acceleration` | 10.0 | m/s² | cap on engine acceleration (the off-the-line torque/traction limit) | 4 (economy), 9 (sports), 13 (race, slicks + aero) |
| `drag_coefficient` | 0.34 | – | Cd; `F_drag = ½·Cd·A·ρ·v²` | 0.25–0.45 road, 0.70–1.10 open-wheel |
| `lift_coefficient` | −0.60 | – | Cl, **negative = downforce** | +0.10 (lifting), 0, −0.30 (winged road car), −3.0 (F1) |
| `friction_coefficient` | 1.10 | – | tyre μ, the friction-circle radius is `μ·N` | 0.5 (wet), 0.7–0.9 (street), 1.0–1.2 (performance), 1.5–1.8 (slicks) |
| `frontal_area` | 1.90 | m² | reference area for drag and lift | 1.5 (F1), 1.9 (coupe), 2.2 (saloon) |
| `air_density` | 1.225 | kg/m³ | ISA sea level, 15 °C | (no range in the config; air is thinner at altitude) |
| `wheelbase` | 2.60 | m | kinematic yaw gain `ω = v·tan δ / L` | 2.2 – 3.0 |
| `max_steer_angle_deg` | 28 | ° | road-wheel angle at full lock | 15 (race), 35 (road) |
| `steer_rate_deg_s` | 360 | °/s | steering slew-rate limit | – |
| `max_brake_decel` | 22 | m/s² | brake capability with infinite grip. Above ~μg it is only a "weak brakes" knob in a straight line. Under `proportional` it also sets how hard braking competes with cornering. | – |
| `rolling_resistance` | 0.014 | – | `F_roll = c_rr·N` | 0.010 – 0.020 |
| `drivetrain_efficiency` | 0.90 | – | crank to contact patch | – |
| `max_speed` | 110 | m/s | numerical safety clamp (396 km/h); also bounds observation 0 | – |
| `yaw_time_constant` | 0.12 | s | first-order lag of the yaw rate; larger = lazier, more understeer | – |

`sim.*`: `dt` 1/60 s (physics step), `substeps` 2, `integrator` `rk4` or
`euler` (semi-implicit), `grip_allocation` (below).

### `sim.grip_allocation`: the two friction-circle modes

Both modes cap the combined tyre force at `μ·N`. They differ in who gets the
grip when the demand exceeds it:

| | `proportional` (default) | `lateral_priority` |
|---|---|---|
| rule | the (lateral, longitudinal) demand vector is scaled back onto the circle, keeping its direction | cornering is served first, and braking or throttle gets whatever is left |
| throttle mid-corner | steals cornering force, so the car runs wide (power-on understeer) | does nothing at the limit ("won't accelerate out of the corner") |
| braking in a corner | trail-braking costs turn-in grip, and braking past the limit still gets a share | steering even slightly past the limit leaves **no tyre braking at all** |
| full brake 50 → 20 m/s | 2.5 s straight, 3.6 s at steer 0.10, 17 s at full lock | 2.5 s straight, **22 s at steer 0.05, ~58 s at steer ≥ 0.25** |

`lateral_priority` is **not** the forgiving mode. At 40 m/s the grip-limited
steering angle is only about 4% of full lock, so a little steering noise at
speed is enough to lose the brakes. That is why the config ships with
`proportional`. `lateral_priority` stays for comparison. (The `Car` class's own
constructor default is `lateral_priority` for backwards compatibility.
`Car.from_config`, which everything uses, follows the config.)

---

## 5. Episodes, laps and reward

### Spawns

On `reset()` the car is placed on the centreline, pointing along the track, at
a speed drawn from `env.start_speed_range` (3–15 m/s, a rolling start). With
`env.random_start: true` (the training default) the spawn point is random.
With `false` it is the start/finish line. `reset(options=...)` can pin
`start_index`, `start_speed`, `track` and `params`.

### Laps

* **Timed laps run start/finish line to start/finish line.** Checkpoint 0
  sits exactly on the line (`s = 0`), and the other checkpoints are evenly
  spaced along the centreline (24/28/36 on the shipped tracks).
* **Ordered checkpoints:** the env remembers which checkpoint is due next, and
  only a forward pass over *that one* advances it. Cutting a sector means the
  counter never advances. Reversing over a checkpoint does not un-count it.
  Crossing the line with every other checkpoint passed completes a lap.
* **Out-lap:** a car spawned more than 1 m from the line starts on an untimed
  out-lap (`info["out_lap"] == True`). Its first crossing of the line pays no
  bonus and counts no lap. It only starts the clock. A spawn within 1 m of the
  line is timed from `t = 0`, which makes that first lap a standing or rolling
  start over the full distance. So every recorded lap time is a full lap.
* `lap`, `lap_times`, `best_lap_time`, `env.laps_to_finish` and the lap bonus
  all count **timed laps only**. During the out-lap `info["lap_time"]` is the
  time since spawn. During a timed lap `info["progress"]` is the lap fraction.
* The crossing instant is interpolated inside the physics step, so lap times
  are not quantised to 1/60 s.

### Termination

| `info["terminal_reason"]` | when | flag |
|---|---|---|
| `laps_finished` | `env.laps_to_finish` (3) timed laps completed | terminated |
| `off_track` | the car's centre point is beyond the track edge (`\|lateral\| > width/2`), and `env.reward.terminate_off_track` is true | terminated |
| `stuck` | less than `env.stuck_min_progress` (5 m) of centreline progress in any `env.stuck_time` (3 s) window | terminated |
| `time_limit` | `env.max_episode_steps` (9000 decisions = 300 s) | truncated |

The **parking guard** measures progress, not speed. A plain "slower than X for
Y seconds" timer can be gamed: a policy whose throttle and brake cancel out
creeps at just over X forever. The progress window also catches driving
backwards and circling in place. A stuck episode pays no extra penalty,
because losing the rest of the episode is the penalty. Charging it as well
would teach the agent that crashing is cheaper than parking.

### Reward

Each term except the lap bonus and the off-track penalty is added **per physics
step** (60 Hz). One agent decision spans `frame_skip` = 2 of them, so the reward
per simulated second does not depend on `frame_skip`.

| term | config key (`env.reward.*`) | default | applied | why |
|---|---|---|---|---|
| progress | `progress` | 1.0 | per metre of forward centreline progress | the dense learning signal. A lap is worth its length (760–1895) whatever line is driven, so going faster pays by collecting it sooner. |
| reverse | `reverse_penalty` | 2.0 | per metre of backward progress, on top of the −1/m the progress term already gives | makes any back-and-forth motion a net loss (+1/m forward, −3/m back) |
| centre | `centre_penalty` | 0.002 | per metre of \|lateral offset\| per physics step (0.12 per metre-second) | a mild pull away from the edges. Kept small so it doesn't forbid a racing line (see [below](#10-why-the-defaults-are-what-they-are)). |
| time | `time_penalty` | 0.02 | per physics step (1.2 per simulated second) | discourages dawdling |
| speed | `speed_reward` | 0.0 | per m/s per physics step | optional shaping, off by default |
| lap bonus | `lap_bonus`, `lap_time_bonus_scale`, `reference_lap_time` | 10, 50, 40 s | once per completed **timed** lap: `lap_bonus + scale · reference / lap_time` | rewards lap time directly: 84.7 at the oval's 26.77 s, 72.2 at the chicane's 32.14 s, 39.8 at grand_prix's 67.03 s |
| off track | `off_track_penalty` | 25 | once, on leaving the track | then the episode ends (`terminate_off_track`) |

Progress is measured by projecting the car onto the centreline. Far off the
track that projection can jump to another part of the circuit (the other
straight of the oval), so each step's progress reward is capped at what the
car could physically have covered, and `projection_jumps` counts how often the
cap bit. Checkpoints use the uncapped projection while the car is on the track
at both ends of a step. There the projection is single-valued, but it hops
across polyline vertices on the inside of a corner, and a capped step could
leave the due checkpoint uncredited for a whole lap.

Scale check (scripted baseline, `evaluate --baseline`, 3 laps from the line):
oval ≈ **+2,430** over 2,447 decisions, chicane ≈ +2,645, grand_prix ≈ +5,547.
An untrained policy scores about **+14** (oval) to +17 (grand_prix) over about
120 decisions before it leaves the track.

---

## 6. Observation

`Box(float32, shape = 7 + n_lidar)`, 18 entries by default, in this order.
The env scales the values into roughly unit ranges and clips them to the Box.
During training `VecNormalize` then standardises them again (running mean/std,
clipped to ±10).

| idx | value | Box range | notes |
|---|---|---|---|
| 0 | `speed / 60` | [0, 2] | m/s over 60 |
| 1 | `yaw_rate · wheelbase / max(speed, 1)` | [−1, 1] | path curvature in wheelbase units, a kinematic slip/steer proxy that stays O(1) at every speed |
| 2 | `yaw_rate / 3` | [−2, 2] | rad/s over 3, + = turning left |
| 3 | heading error to the **next due checkpoint** / π | [−1, 1] | + = the checkpoint is to the left |
| 4 | heading error to the centreline tangent / π | [−1, 1] | at the nearest centreline vertex |
| 5 | `lateral_offset / (width / 2)` | [−4, 4] | + = driver's left. The car is terminated at ±1 unless `terminate_off_track` is false. |
| 6 | `s / track_length` | [0, 1) | position around the lap, 0 at the start/finish line |
| 7 … 6+n | lidar distance / `lidar_max_range` | [0, 1] | `n_lidar` (11) rays spread evenly over `lidar_fov_deg` (180°): −90° (right) … 0° (ahead) … +90° (left) relative to the heading, cast against both track edges, max 200 m |

Things the policy does **not** see: the physics parameters (under domain
randomisation it has to infer grip from how the car behaves), track
curvature, and anything beyond the lidar fan. The rays are its only preview of
corners. On a single fixed track, index 6 lets it memorise *where* it is. With
`randomize_track` that position means something different on each circuit.

---

## 7. Action space

`Box(low=[-1, 0, 0], high=[1, 1, 1], float32)` = `[steer, throttle, brake]`.

* `steer` is the fraction of full lock, **positive = left** (counter-clockwise,
  matching the heading convention). The road wheel then slews toward
  `steer · max_steer_angle_deg` at `steer_rate_deg_s`. At the defaults, lock to
  lock takes 0.16 s.
* `throttle` and `brake` are pedals in [0, 1], and both can be pressed at once:
  the longitudinal demand is `engine − brake`. The brakes (22 m/s²) are much
  stronger than the engine cap (10 m/s²).
* Each action is repeated for `env.frame_skip` = 2 physics steps, so the agent
  decides at **30 Hz**. `env.action_smoothing` (default 0) optionally low-pass
  filters the actions.
* NaN or out-of-range actions are sanitised by the env and never reach the physics.

### The stable-baselines3 "symmetric Box" warning

The SB3 env checker (step 2 of `test_env.py`) prints:

> We recommend you to use a symmetric and normalized Box action space (range=[-1, 1])

**What it means:** PPO's Gaussian policy samples unbounded actions, and SB3
clips them to the Box before calling `env.step`. A new policy's mean is
about 0 with std 1, which is centred in a [−1, 1] box. With [0, 1] pedals,
about half of all samples are clipped to exactly 0.

**Why it is acceptable here:** PPO computes log-probabilities on the
*unclipped* samples, so the policy gradient is still correct. The clipping only
changes what the policy does before it has learned anything, and the next
point deals with that. The pedal action space is part of the env's interface
and was kept.

**The action-mean bias:** with a zero mean, each pedal averages about 0.32. With
brakes rated 22 m/s² against a 10 m/s² engine cap, equal pedal pressure
decelerates the car at about 3.9 m/s². The rolling start bleeds away within a
second or two, and most early episodes ended `stuck` having seen no racing
(measured: 21–24 of 30 episodes, about 21 m of progress each). A **new**
policy therefore starts with its action-mean bias set to throttle +0.5 and
brake −0.5 (`train.bias_toward_driving`). The expected pedals become about 0.49
throttle and 0.17 brake, net +1.2 m/s². The same untrained policy now drives
into the corners it has to learn: 0 of 30 episodes stuck, about 40 m of
progress, a mean speed of 11.6 m/s. The full action range stays reachable, and
learning can move either mean anywhere. Resumed models keep their saved
weights. `train --dry-run` prints the bias in effect
(`[0.0, 0.5, -0.5]` for a new model).

---

## 8. Physics model

Per physics step (`sim.dt` = 1/60 s, split into `sim.substeps` = 2 RK4 substeps):

```
steering      δ moves toward steer·δmax by at most steer_rate·dt              |δ| ≤ δmax
aero          q = ½·ρ·A·v²      F_drag = Cd·q      F_down = −Cl·q
normal load   N = max(m·g + F_down, 0.001·m·g)            (a lifting body can't invert grip)
grip budget   G = μ·N                                      (friction-circle radius)
engine        F_eng  = throttle · min(P·η / max(v, 1 m/s), m·a_max)
brake, roll   F_brk  = brake · m·a_brk · k(v)      F_roll = c_rr·N · k(v)      k(v) = min(v / 0.5 m/s, 1)
demand        ω_des = v·tan δ / L      F_lat,dem = m·v·ω_des      F_long,dem = F_eng − F_brk
circle        proportional:      (F_lat, F_tyre) = (F_lat,dem, F_long,dem) · min(1, G / |(F_lat,dem, F_long,dem)|)
              lateral_priority:  F_lat = clamp(F_lat,dem, ±G)    F_tyre = clamp(F_long,dem, ±√(G² − F_lat²))
speed         dv/dt = (F_tyre − F_drag − F_roll) / m                       0 ≤ v ≤ max_speed
yaw           dr/dt = (F_lat / (m·max(v, 1)) − r) / τ                      (first-order lag)
              after every substep:  |r| ≤ √(G² − F_tyre²) / (m·max(v, 1))  (yaw cap)
pose          dx/dt = v·cos ψ      dy/dt = v·sin ψ      dψ/dt = r         ψ wrapped to [−π, π)
```

Details that matter:

* **Drag and rolling resistance sit outside the friction circle.** They are not
  tyre forces, so they use up no grip. The consequence is that the g-g dot can
  legitimately sit outside the grip circle under hard braking at high speed, by
  (drag + rolling)/weight, about 9% at 60 m/s.
* **The yaw lag is a delay, not a source of grip.** Without the cap, `v·r` kept
  its old value for about τ after the allocation had already given the brakes
  their share. The car briefly got both: braking in a limit corner measured
  19–27% outside the circle, and pulsing the brake at 30 Hz turned the car 42%
  further for the same speed loss. The cap makes the worst tyre-generated
  combined acceleration exactly 1.000 of grip. A smooth driver doesn't notice:
  pure-pursuit lap times move by less than 0.01 s.
* The brake and rolling-resistance taper below 0.5 m/s stops them pushing a
  stationary car backwards. **There is no reverse**: speed is clamped at 0.
* Nothing non-finite can escape `Car.step`. Inputs are sanitised, and a NaN
  state is rolled back to the previous one (`numeric_fallbacks` counts that).
* Telemetry `lat_g` is the *actual* lateral acceleration `v·r/g` (+ = left).
  `lat_g_target` is what the tyres are aiming for, before the lag.

### Measured on the default car

1150 kg, 400 bhp, Cd 0.34, Cl −0.60, μ 1.10, measured by driving `Car` directly
with scripted inputs:

| quantity | 200 bhp | **400 bhp (default)** | 800 bhp |
|---|---|---|---|
| 0–100 km/h | 4.07 s | **2.89 s** | 2.84 s |
| 0–200 km/h | 19.33 s | **8.83 s** | 5.96 s |
| top speed | 242.3 km/h | **308.4 km/h** (85.67 m/s) | 391.1 km/h |

* Top speed matches the analytic balance `P·η = F_drag + F_roll` to 0.000% at
  all three powers.
* 0–100 hardly changes with power because `m·a_max` = 11.5 kN binds below
  `P·η / (m·a_max)`: 23 m/s at 400 bhp, 47 m/s at 800. That is the traction cap
  working as designed. At rest the grip (12.4 kN) exceeds the cap, so the cap
  is what limits the launch.
* Skidpad (steady-state cornering limit): **1.115 g at 15 m/s, rising to
  1.203 g at 40 m/s** from downforce. It matches `μN/m` to 0.17%.
* A car entering a corner too fast runs wide at the grip-limited radius
  `m·v²/(μN)` (matched to within 0.2% at 20 and 45 m/s).
* RK4 and semi-implicit Euler agree to within 0.3%.
* Throughput: about 28–30 µs per `Car.step` (33,000–36,000 steps/s, over 500×
  real time on one core). The full env step with frame_skip 2, projection and
  11 lidar rays runs about 4,000–5,000 decisions/s in a single process.

### Limitations (by design, to stay fast)

* **Kinematic bicycle:** no tyre slip angles, no load transfer, no separate
  axles, so no oversteer or spin. Past the limit the car simply runs wide.
* **No tyre scrub:** the lateral force stays perpendicular to the heading, so a
  car past the limit does **not** shed speed by sliding. Only drag, rolling
  resistance and whatever braking the allocation allows slow it down.
* No gearbox or torque curve (constant power above the traction cap), no
  reverse, no engine braking, no weather or tyre wear.
* **Track limits apply to a point:** "off track" means the car's centre is
  beyond the edge, and the car's width is ignored. There are no walls or
  collisions: leaving the track just ends the episode.
* **The only look-ahead the agent has is the lidar** (11 rays, 200 m, 180°). It
  gets no curvature preview and no map.

---

## 9. Tracks

| track | lap | width | checkpoints | tightest radius | character |
|---|---|---|---|---|---|
| `oval` | 759.8 m | 15.0 m | 24 | 61.1 m | two 160 m straights, two 70 m horseshoes; one corner speed to learn |
| `chicane` | 851.1 m | 13.0 m | 28 | 36.4 m | the oval plus a 46 m-radius left-right-left esse in the back straight |
| `grand_prix` | 1895.3 m | 13.5 m | 36 | 24.4 m | 356 m main straight, tight 60 m turn 1, 130 m flat-out sweeper, 44 m chicane, 26 m hairpin on its own spur |

Pure-pursuit baseline reference: flying laps of **26.77 s / 32.14 s / 67.03 s**.
The first lap from the line, with a rolling start drawn from 3–15 m/s (seed 0),
is 27.66 / 33.08 / 67.88 s (`proportional`; `lateral_priority` is within
0.02 s). Top speeds are 148.8 / 157.8 / 185.7 km/h.

| oval | chicane | grand_prix |
|---|---|---|
| ![oval](tracks/previews/oval.png) | ![chicane](tracks/previews/chicane.png) | ![grand_prix](tracks/previews/grand_prix.png) |

The previews come from `python car_racing/scripts/plot_track.py`. It uses
matplotlib if installed, else pygame. It writes to `car_racing/tracks/previews/`
by default, which **overwrites** the shipped previews, so use `--out DIR`
elsewhere. Other flags: `--tracks NAME ...`, `--backend`, `--no-checkpoints`.

### JSON schema

A track is a JSON file of coarse centreline waypoints in metres.
`env/track.py` smooths them into a closed centripetal Catmull-Rom spline and
resamples it every `track.resample_spacing` (2 m). From that it derives
tangents, left-normals, both edges, checkpoints and the lidar geometry.

```json
{
  "name": "oval",
  "description": "free text, shown in banners",
  "width": 15.0,
  "closed": true,
  "start_index": 0,
  "n_checkpoints": 24,
  "waypoints": [[-80.0, -70.0], [-66.667, -70.0], ...]
}
```

* `width` is the **full** width in metres. The optional `widths` list gives
  one width per waypoint.
* `closed` must be true.
* `start_index` is the waypoint where the start/finish line (s = 0, checkpoint
  0) sits.
* `n_checkpoints` sets how strict lap validation is.
* The optional `smooth: false` uses the raw polygon, for debugging only.
* Don't repeat the first waypoint at the end. Either winding direction works,
  since the loader stores the loop counter-clockwise.
* Space waypoints to fit the corner: a spline passes *through* every point.

**[`tracks/README.md`](tracks/README.md) is the full reference**, covering the
schema, the conventions other modules rely on (left/right edges, signed
lateral offset, checkpoint 0 on the line) and a checklist for adding a track.

### Adding your own

1. Write `car_racing/tracks/<name>.json`. The loop must not cross itself, and
   no part may come closer to another part than `width`.
2. Check it:
   `python -c "from car_racing.env import Track; print(Track.load('<name>').summary())"`.
   The tightest radius must be comfortably larger than `width/2`, or the inside
   edge folds through itself. Then render a preview with
   `python car_racing/scripts/plot_track.py --tracks <name> --out previews_tmp`.
3. Drive it: `python -m car_racing.viz.manual_drive --track <name>`.
4. Use it with `--track <name>` on any script. It joins the `randomize_track`
   pool automatically, because every `*.json` in `tracks/` is in it.

---

## 10. Why the defaults are what they are

These values came out of a review that measured the alternatives. Change them
knowing what they fixed.

| setting | value | reason |
|---|---|---|
| `env.frame_skip` + `training.gamma` | 2 + 0.997 | Decisions at 30 Hz with γ = 0.997 give an effective horizon of 1/(1−γ) = 333 decisions ≈ **11 s**, longer than any braking zone. At 60 Hz and 0.995 it was 3.3 s. In grand_prix branch tests, "never brake, crash later" then out-scored braking in 20 of 160 cases. frame_skip 2 also halves the decisions per lap. |
| `env.lidar_max_range` | 200 m | 80 m was shorter than every braking zone above 150 km/h. The agent could not see a corner until it was too late to brake for it. |
| `env.reward.centre_penalty` | 0.002 | At 0.02 it cancelled about 86% of what a racing line gained: a line lapping 12% faster earned only 1.8% more. The agent was paid to hug the centreline. |
| lap bonus | 10 + 50·40/t (≈40–85) | The old 120/400 bonus was worth a whole lap of progress reward. It carried over 99% of the return's variance, drowning out the dense signal, and it was paid at a spawn-dependent gate the agent couldn't observe. It is now modest and paid at the start/finish line. |
| untimed out-lap | – | Previously the first lap after a random spawn could be up to one checkpoint sector short (31.7 m on the oval, 52.6 m on grand_prix) and become the "best lap". Now every timed lap is exactly one lap. |
| parking guard | 5 m per 3 s | A speed threshold could be gamed by creeping just above it, and early episodes burned the full step budget going nowhere. |
| action-mean bias | throttle +0.5, brake −0.5 | Without it an untrained policy brakes to a standstill ([section 7](#7-action-space)). |
| `env.start_speed_range` | 3–15 m/s | A rolling start gives an untrained policy some motion to learn from. |
| `sim.grip_allocation` | proportional | `lateral_priority` removes all braking once the steering is past the limit, and at speed exploration noise alone gets it there ([section 4](#simgrip_allocation-the-two-friction-circle-modes)). |
| `env.max_episode_steps` | 9000 (300 s) | Enough for an out-lap plus 3 laps of grand_prix. The baseline needs about 6,100 decisions from the line. |
| `training.eval_freq`, `n_eval_episodes` | 250k, 3 | Evaluation runs full single-env races, so frequent evaluation can cost more time than training. |
| `training.device` | cpu | For a 2×256 MLP the GPU round-trip costs more than it saves (SB3 warns about this too). |

---

## 11. Training

### Before the first run

```bash
python -m car_racing.training.train --dry-run
```

This builds the whole stack: config, `SubprocVecEnv`, `VecNormalize` and the
PPO model. It prints the hyperparameters actually in effect and the action
bias, then steps 2000 transitions with the untrained policy and prints
throughput, episode endings and the `info["params"]` seen inside a worker. It
trains nothing and saves nothing, not even folders. Use it after any config
change.

### Choosing `--n_envs`

`SubprocVecEnv` on Windows spawns worker processes, and its per-step pipe
traffic, not the physics, is the bottleneck. So more workers help less and
less. Rollout-only throughput from `--dry-run` on the development machine (20
logical cores, `--dry-run-steps 12000`, including the policy's forward pass
but no gradient updates):

| `--n_envs` | 1 | 4 | 8 (default) | 12 |
|---|---|---|---|---|
| transitions/s | 1,042 | 2,527 | 3,773 | 4,436 |

Benchmark your own machine the same way, then with a short real run that
includes the PPO updates. The console table's `time/fps` is the number to
compare:

```bash
python -m car_racing.training.train --dry-run --n_envs 12 --dry-run-steps 20000
python -m car_racing.training.train --n_envs 8 --total_timesteps 300000 --run_name bench_n8 --no-eval --checkpoint_freq 0
```

Delete the `bench_*` files from `car_racing/training/models/` and
`car_racing/training/tb/` afterwards. The PPO rollout is `n_steps × n_envs`
transitions (2048 × 8 = 16,384 by default), so changing `n_envs` also changes
how much data each update sees and how many updates a million steps buys. At
12 workers each update sees 24,576 transitions: fewer, larger updates.
`batch_size` (4096) should divide the rollout. The trainer warns if it doesn't,
and clamps it when `n_envs` is 1.

### Device

`training.device: cpu` is the default and usually the fastest. The policy is a
2×256 MLP, and the time goes into stepping environments, not matrix
multiplies. `--device cuda` works if torch has CUDA. The banner shows which
device was chosen. Compare `time/fps` if you're curious.

### A first run

```bash
python -m car_racing.training.train                                   # oval, fixed physics, 3M steps, 8 workers
python -m car_racing.training.train --track chicane --run_name chicane_v1 --total_timesteps 5e6
```

* **Timesteps are agent decisions summed over workers.** 1M decisions at 30 Hz
  is about 9.3 hours of simulated driving, roughly 1,200 oval laps' worth.
* **Start with the oval and fixed physics.** Its one corner speed makes it the
  quickest place to confirm that learning works. The default 3M is a starting
  budget, not a promise: no reference training curve ships with the project.
  If `racing/lap_time_best` is still falling and `eval/mean_reward` still rising
  when a run ends, continue it with `--resume` and a larger target instead of
  starting over. Expect chicane, grand_prix, domain randomisation and
  `randomize_track` each to need more steps than the fixed oval.
* **Give every experiment its own `--run_name`.** A run overwrites the
  `<run_name>_*` files of an earlier run with the same name.
* `Ctrl+C` stops training cleanly and still saves the final model and its
  statistics.

### What learning looks like in TensorBoard

```bash
tensorboard --logdir car_racing/training/tb      # then open http://localhost:6006
```

Each run logs to `car_racing/training/tb/<run_name>_<n>/`. Anchors for reading
the curves, as measured on this code:

* **An untrained policy** has `rollout/ep_len_mean` ≈ 120 decisions (4 s: it
  drives off at the first corner) and `rollout/ep_rew_mean` ≈ +14 (oval) to +17
  (grand_prix). `racing/off_track_rate` is ≈ 1.0, `racing/stuck_rate` ≈ 0 and
  `racing/mean_speed` ≈ 11.6 m/s.
* **A policy at pure-pursuit level** finishes the 3-lap race. From the line
  that takes 2,447 decisions and scores about +2,430 on the oval; on
  grand_prix it takes 6,071 decisions and scores about +5,547. Training spawns
  are random, so the out-lap adds on average another half lap of decisions and
  progress reward. The flying-lap reference is 26.77 s (oval), 32.14 s
  (chicane) and 67.03 s (grand_prix).

A run that is learning shows:

1. `rollout/ep_rew_mean` rising and `rollout/ep_len_mean` climbing up from
   about 120 as the car survives more corners. Both jump once it starts
   finishing races.
2. `racing/off_track_rate` falling away from 1.0 and `racing/progress`
   (metres per episode) rising.
3. `racing/laps_completed` leaving 0. That is the first complete, valid lap.
4. `racing/lap_time_best` falling toward the pure-pursuit reference, and with
   luck below it. It reads **0 until the first lap**, so ignore it before step 3.
   Training actions are sampled, not greedy, so training laps are usually
   slower and noisier than deterministic evaluation or `watch`.
5. `eval/mean_reward` (3 deterministic episodes every 250k steps, random
   spawns, so noisy) trending up. The best of these picks `<run>_best/best_model.zip`.

**Warning signs.** These are rules of thumb, not measured thresholds.

* `racing/stuck_rate` climbing toward 1 while `rollout/ep_len_mean` stays
  around 100 decisions (the 3 s parking window plus the roll-down): the policy
  has learned to park. This usually follows a reward edit that made driving
  net-negative.
* `racing/off_track_rate` pinned at 1.0 with `racing/progress` flat long after
  the first few hundred thousand steps.
* `rollout/ep_rew_mean` rising while `racing/progress` and laps stay flat: the
  reward is being earned by something other than driving (check your reward
  edits).
* `train/approx_kl` persistently above ~0.05, or `train/clip_fraction` above
  ~0.3: updates are too large, so lower `--learning_rate`.
  `train/explained_variance` stuck at or below 0: the value function is not
  learning. `train/std` collapsing toward 0 early means exploration is gone.
* A crash with "non-finite observation" or "non-finite reward": the env raises
  rather than feeding NaN to the policy. Look at the physics parameters.

### Metrics reference

SB3's standard scalars are `rollout/ep_rew_mean` and `rollout/ep_len_mean`
(raw, un-normalised reward, because the `Monitor` sits inside `VecNormalize`),
`time/fps`, `train/*` and `eval/mean_reward` / `eval/mean_ep_length`. The
`racing/*` group is written by `RacingMetricsCallback` after every rollout,
computed from the env's `info` dicts:

| tag | meaning |
|---|---|
| `racing/lap_time_best` | fastest timed lap among the last 400 completed laps, s (0 = none yet) |
| `racing/lap_time_last` | most recently completed lap, s |
| `racing/lap_time_mean` | mean of the last 400 laps, s |
| `racing/laps_completed` | mean timed laps per finished episode (last 100 episodes) |
| `racing/laps_total` | laps in the 400-lap window (saturates at 400) |
| `racing/progress` | mean centreline metres per finished episode (last 100) |
| `racing/off_track_rate` | fraction of the last 100 finished episodes that ended off track |
| `racing/stuck_rate` | fraction of the last 100 finished episodes that ended stuck |
| `racing/mean_speed` | mean speed over the rollout, m/s |
| `racing/episodes` | finished episodes so far this session |
| `racing/episode_length` | mean episode length in decisions (last 100) |

### Fixed physics or domain randomisation

* **Fixed** (the default, `domain_randomization.enabled: false`) specialises
  the policy on exactly the car in `car.*`.
* **Randomised** (`--domain-randomization`, or `--enabled true`) draws each
  listed parameter uniformly on every reset, from
  `training.domain_randomization.params`: mass 900–1400, bhp 200–700,
  max_acceleration 7–13, Cd 0.25–0.45, Cl −1.2 to +0.05, μ 0.75–1.40. The
  result is a setup-agnostic driver that has to infer the car from how it
  behaves, since the parameters are not observed. With randomisation on,
  `--randomize_track true` also draws a random circuit from `tracks/` on each
  reset. It has no effect while randomisation is off.
* **Pinning parameters from the command line:** with randomisation on, any
  `car.*` value given on the command line is removed from the randomised set,
  so `--domain-randomization --bhp 800` means exactly 800 bhp. This covers
  values that differ from the file and any key named explicitly. The banner
  lists `randomised: ...` and `pinned by CLI: ...`. `evaluate` applies the same
  pinning.
* `--fixed-params` forces randomisation off whatever the file says.

### What gets saved (`car_racing/training/models/`)

| file | what |
|---|---|
| `<run>_final.zip` | the policy at the end (or at Ctrl+C) |
| `<run>_vecnormalize.pkl` | its observation/reward normalisation statistics |
| `<run>_best/best_model.zip` | the policy with the best `eval/mean_reward` |
| `<run>_best/vecnormalize.pkl` | the statistics that best model was evaluated with (saved at the same moment) |
| `<run>_best/evaluations.npz` | the evaluation history |
| `<run>_<N>_steps.zip` | periodic checkpoints every `checkpoint_freq` (100k) transitions |
| `<run>_vecnormalize_<N>_steps.pkl` | their statistics |
| `<run>_monitor/<rank>.monitor.csv` | per-worker episode CSVs, only with `--monitor-csv` |

**Why the `.pkl` files matter.** With `training.normalize: true` the policy was
trained on *standardised* observations. The same policy fed raw observations
drives like a drunk. `watch` and `evaluate` find the right file by name
(`find_vecnormalize`), using exactly the pairings in the table. The generic
`<name>.zip` pairs with `<name>_vecnormalize.pkl`, so if you copy or rename a
model, copy its `.pkl` under the matching name. There is deliberately no
"only `.pkl` in the folder" guess, since it could pair a model with another
run's statistics. A run trained with `normalize: false` removes any stale
`.pkl` of the same name.

`models/` and `tb/` grow with every run (a checkpoint every 100k transitions).
Raise `checkpoint_freq` if disk space matters, and keep them out of version
control.

### Resuming

```bash
python -m car_racing.training.train --resume car_racing/training/models/ppo_racer_final.zip --total_timesteps 6e6
```

* `--total_timesteps` is the **target total** on resume, not "this many more".
  A 3M model resumed with `6e6` trains 3M more. If the model is already at or
  past the target, the trainer says `nothing to train ...` and exits 0.
* The matching `VecNormalize` statistics are loaded (a warning if none are
  found, since fresh statistics disturb the policy). Their discount is reset to
  the config's `gamma`.
* The config's PPO hyperparameters replace the saved ones: `learning_rate`,
  `n_steps`, `batch_size`, `n_epochs`, `gamma`, `gae_lambda`, `clip_range`,
  `ent_coef`, `vf_coef` and `max_grad_norm`. So you can lower the learning rate
  for a fine-tuning phase. `net_arch` and `use_sde` are fixed by the saved
  weights, and a mismatch only prints a warning.
* Any model file works: `..._final.zip`, a checkpoint `..._<N>_steps.zip` or
  `..._best/best_model.zip`. With the same `--run_name`, the TensorBoard curves
  continue in the run's latest folder. The result is saved under the current
  `--run_name`, so resuming `ppo_racer_final.zip` with the default name
  overwrites it at the end.

---

## 12. Watching and evaluating

### `watch`: see a policy (or the baseline) race

```bash
python -m car_racing.viz.watch                                  # the run's best model, config track
python -m car_racing.viz.watch --model car_racing/training/models/ppo_racer_final.zip --track grand_prix --episodes 3
python -m car_racing.viz.watch --random_start false --record laps.mp4
python -m car_racing.viz.watch --baseline --bhp 800            # scripted driver, 800 bhp
```

* **Model discovery** (no `--model`, or `--model DIR`): for `training.run_name`
  under `training.save_dir`, it takes `<run>_best/best_model.zip` first, then
  `<run>_final.zip`, then the checkpoint with the highest `N`. Only if the run
  left none of those does it take the newest model zip anywhere. It prints the
  choice and the reason (`[watch] chose ... (best evaluated policy)`). With no
  model at all it drives the pure-pursuit baseline and says so on screen.
* **Flags:** `--model PATH|DIR`, `--episodes N`, `--track NAME` (also turns off
  `randomize_track`), `--record PATH`, `--baseline`, `--no-display`,
  `--max-steps N` (per episode), and `--deterministic` (the default) or
  `--stochastic`. Every config flag works too, which is the quickest way to see
  how a policy copes with a car it wasn't trained on.
* **Spawns follow the config.** `random_start: true` means each episode starts
  with an out-lap. Use `--random_start false` to start on the line.
* **Keys:** `Esc`/`Q` quit, `P` pause, `R` next episode, `L` lidar, `C` chase camera.
* Playback runs in real time: one env step per `sim.dt × frame_skip`, 30
  steps/s. `--record` uses the same rate. Without `imageio`, `--record laps.mp4`
  writes `laps/frame_00000.png ...` and warns.
* **Missing statistics warning:** if a model has no matching `VecNormalize`
  file while `training.normalize` is true, `watch` prints a boxed `!!!`
  warning and shows a red "NO VecNormalize STATS" plate on the map, because
  that policy is being fed raw observations. Statistics of the wrong shape are
  ignored, which triggers the same warning. A model whose observation size
  doesn't match the env (for example, `n_lidar` changed) is refused with exit
  code 2.
* It prints one summary line per episode (laps, best lap, mean speed, reward,
  steps, ending) and a final best/mean lap.

### `evaluate`: headless numbers

```bash
python -m car_racing.training.evaluate --model car_racing/training/models/ppo_racer_best/best_model.zip --episodes 10
python -m car_racing.training.evaluate --model <zip> --sweep friction_coefficient=0.8,1.0,1.2 --json results.json
python -m car_racing.training.evaluate --baseline --sweep bhp=200,400,800 --track oval
```

* **Default model:** without `--model`, `evaluate` picks exactly the file
  `watch` would: the run's best evaluated policy, then its final model, then
  its newest checkpoint (the choice is printed). The matching statistics are
  loaded automatically (`--no-vecnormalize` turns that off).
* **Every episode starts on the start line** (with a 3–15 m/s rolling start),
  because comparisons, sweeps above all, are only fair when every episode starts
  the same way. `evaluate` forces `env.random_start = false` unless you set it
  explicitly (`--random_start true`, `--env.random_start true` or
  `--set env.random_start=true`). Lap 1 is therefore a rolling start, and the
  best lap is normally lap 2 or 3.
* **Per-episode table:** `steps`, timed `laps`, `best lap`/`mean lap` (s),
  `mean v`/`max v` (m/s), `off` (off-track events), `dist m` (centreline
  progress), `reward` (raw) and `ended` (`laps_finished`, `off_track`, `stuck`,
  `time_limit` or `max_steps`). Below it are totals: laps per episode, best and
  mean lap, mean speed, off-track per episode, mean distance, mean reward and
  finish rate.
* `--sweep KEY=V1,V2,...` re-runs the evaluation for each value of any config
  leaf and prints a comparison table. Domain randomisation is switched off for
  a sweep, since it would overwrite the swept value. `--sweep name=oval,chicane`
  sweeps tracks.
* `--baseline` drives the scripted pure-pursuit driver instead of a model. It
  re-reads the physics and the track at every episode, so sweeps and
  randomisation reach its speed planning. Measured: `--baseline --sweep
  bhp=200,400,800 --track oval` (10 episodes each) gave best laps of **27.68 /
  26.77 / 26.47 s**.
* `--json PATH` writes everything: settings, aggregates and one record per
  episode with `lap_times`, `sim_time` (simulated seconds), `reason` and
  `truncated`.
* Other flags: `--episodes N` (default 10), `--track NAME`, `--stochastic`,
  and `--max-steps N`, a per-episode cap that records a truncated `max_steps`
  row and moves on.

Example (baseline, oval):

```
 ep track         steps  laps  best lap  mean lap   mean v   max v  off    dist m     reward  ended
  1 oval           2447     3     26.77     27.18    27.91   41.33    0    2279.7     2429.8  laps_finished
  2 oval           2454     3     26.77     27.27    27.83   41.33    0    2279.4     2428.6  laps_finished
  episodes 2   laps 6 (3.00/ep)   best lap 26.77 s   mean lap 27.23 s
  mean speed 27.87 m/s (100.3 km/h)   off-track 0.00/ep   mean distance 2280 m   mean reward 2429.2   finished 100%
```

### Reading the telemetry panel

`manual_drive`, `watch` and the env's `render_mode="human"` all draw the same
window: the map on the left and a sidebar on the right.

**Map:** asphalt with red/white kerbs on every corner tighter than an 80 m
radius. It shows the checkpoint gates, a chequered start/finish line and a
dashed centreline (`render.show_racing_line`), plus the lidar rays the policy
sees (`L`), a fading trail and the car (steered front wheels, body red when off
track). In baseline mode a yellow ring marks the pure-pursuit aim point. The
track name, length, camera mode (`C`: fit or chase) and scale in px/m sit at
the top left of the map, with any banner or warning plate below them. The
scale bar is at the bottom left.

**Sidebar**, top to bottom:

| block | shows |
|---|---|
| header | track name. Subtitle: TELEMETRY, MANUAL DRIVE, the model's file name, or PURE-PURSUIT BASELINE. Pills: **OFF TRACK** (red), **SLIP** (orange, meaning the friction circle clipped the grip demand this step), **PAUSED**. |
| speed | km/h (large), m/s, yaw rate °/s. The compass needle shows the heading, with the readout as a compass bearing (clockwise from north = map up) plus an 8-point cardinal, e.g. `346.8° N`. |
| DRIVER INPUTS | THROTTLE and BRAKE %. STEER is a centre bar that fills toward the turn, with the road-wheel angle as `L 1.1°` or `R 0.1°`. |
| LAP TIMING | the running clock (muted on the out-lap). `LAP n/N`, or a yellow **OUT LAP**, or `LAP n` in free practice. **BEST** (purple): the fastest lap this viewer has seen, or the env's best if faster. **LAST**. **DELTA**: the live gap to the best lap at the same lap fraction, read from that lap's recorded time profile. Green means ahead, and it shows `--.---` before the first lap and on the out-lap. **CP**: the next due checkpoint / total. The LAP PROGRESS bar becomes "OUT LAP - TO THE LINE" on an out-lap. |
| GRIP / G-G | Friction-circle plot. The blue circle is the current grip limit in g (it grows with speed as downforce builds), and the faint ring is 1 g. The dot is (lateral, longitudinal) g: left = turning left, up = accelerating. It trails recent samples and runs green → amber → red with grip use. Readouts: LAT (actual `v·r/g`), LONG (includes drag and rolling resistance), LIMIT, DOWNF and DRAG (kN), POWER (hp delivered to the road) and a GRIP USED bar (demand / limit). |
| PHYSICS IN EFFECT | BHP, MASS, Cd, Cl, mu, ACCEL. Yellow means the value differs from the config the viewer started with, i.e. a randomisation draw or a hot reload. |
| caller lines | `watch`: `EP n/N  REWARD`. Baseline mode adds `AIM` (the planned target speed). |
| SPEED TRACE | a rolling speed history, labelled with its scale (km/h) and time span |
| footer | DIST (centreline metres this episode), LATERAL (m, + = left), key help |

On short windows the lower blocks are dropped rather than overlapped. The
window size and panel width are `render.width/height/panel_width`.

### Using the environment from Python

```python
import gymnasium as gym
import car_racing.env                                  # registers CarRacing-Circuit-v0
from car_racing.config import load_config
from car_racing.env import CarRacingEnv, make_env

env = CarRacingEnv(load_config(overrides={"car.bhp": 600}), track="grand_prix", render_mode="human")
env = gym.make("CarRacing-Circuit-v0", track="chicane")        # same env, default config
obs, info = env.reset(seed=0, options={"start_index": 0, "start_speed": 0.0})
```

`make_env(config, rank=i, seed=s, info_level="lean")` returns the picklable
thunk the trainer hands to `SubprocVecEnv`. `render_mode="rgb_array"` renders
off-screen and never opens a window.

`info` keys: `lap`, `lap_time`, `last_lap_time`, `best_lap_time`, `lap_times`,
`progress`, `total_progress_m`, `speed`, `lateral_offset`, `off_track`,
`next_checkpoint`, `checkpoints_hit`, `out_lap`, `telemetry` (forces, g, power,
grip use and more from the physics), `params` (the car in effect), `track_name`
and `action`. Every step adds `laps_this_step` and `stuck`. The final step adds
`episode_laps`, `episode_best_lap`, `terminal_reason`, `episode_progress_m`
and `projection_jumps`. With `info_level="lean"`, which the training workers
use to keep the inter-process pipes small, `telemetry`, `params`, `lap_times`
and `action` are left out.

---

## 13. Layout

```
car_racing/
├── README.md               this file
├── requirements.txt
├── config.yaml             every tunable number: car, sim, track, env/reward, training, render
├── config.py               YAML loading, auto-generated CLI flags, overrides, hot-reload watcher
├── physics/
│   └── car.py              Car / CarParams / CarState: kinematic bicycle + friction circle
├── env/
│   ├── track.py            Track: spline centreline, edges, checkpoints, projection, lidar raycasts
│   └── car_env.py          CarRacingEnv (gymnasium), make_env, CarRacing-Circuit-v0 registration
├── tracks/
│   ├── oval.json  chicane.json  grand_prix.json
│   ├── README.md           JSON schema, conventions, how to add a track
│   └── previews/           PNGs rendered by scripts/plot_track.py
├── training/
│   ├── train.py            PPO training: SubprocVecEnv, VecNormalize, callbacks, --resume
│   ├── evaluate.py         headless evaluation, --sweep, --baseline, --json
│   ├── models/             created by training (models, checkpoints, statistics)
│   └── tb/                 created by training (TensorBoard logs)
├── viz/
│   ├── render.py           pygame renderer and telemetry sidebar
│   ├── manual_drive.py     keyboard driving with config hot-reload
│   └── watch.py            watch a policy or the pure-pursuit baseline, --record
└── scripts/
    ├── test_env.py         smoke test: spaces, env checkers, fuzz, tracks, DR, determinism, VecEnv, throughput
    └── plot_track.py       track previews to PNG
```

`test_env.py` and `plot_track.py` run as plain scripts
(`python car_racing/scripts/test_env.py`) or as modules. Everything else runs
as a module (`python -m car_racing....`).

---

## 14. Troubleshooting

**`ModuleNotFoundError: No module named 'car_racing'`.** You ran a module as a
file (`python car_racing/training/train.py`), ran from the wrong directory, or
cloned into a folder with another name (it must be `car_racing`, see
[Setup](#2-setup)). `cd` to the repo root (the folder containing `car_racing/`)
and use
`python -m car_racing.training.train`. Only the two scripts in `scripts/` can
be run by path.

**Windows: workers crash at start-up, or "An attempt has been made to start a
new process before the current process has finished its bootstrapping phase".**
Windows has no `fork`, so `SubprocVecEnv` uses `spawn`, which re-imports the
launching module in every worker. `train.py` keeps all process creation under
`if __name__ == "__main__":`. If you write your own training script, do the
same, and build envs with `make_env(...)` thunks, which pickle cleanly.

**Headless machine or SSH, no display.** Set `SDL_VIDEODRIVER=dummy` (in
PowerShell: `$env:SDL_VIDEODRIVER = "dummy"`). `watch --no-display --record out.mp4`
renders off-screen. If pygame cannot open a window, the renderer warns and
falls back to an off-screen surface on its own. Training never opens a window.

**CPU or GPU?** Use the CPU (the default). If you set `--device cuda`, SB3
warns that PPO with an MLP policy is meant for the CPU. That is expected, and
usually right. `auto` picks CUDA when it is available.

**Training is slow.**
* Benchmark `--n_envs` ([above](#choosing---n_envs)). On Windows the
  inter-process pipes limit throughput long before the CPU does: going from 8
  to 12 workers bought only 18% more on the development machine.
* Evaluation runs up to 3 full races in a single env every `eval_freq`
  transitions. Raise `--eval_freq`, lower `--n_eval_episodes`, or use `--no-eval`
  for throwaway runs.
* Check the banner's `device` line. `cpu` is usually the fastest here.

**The car does nothing, or episodes end almost immediately, early in
training.** That is normal at the very start: the untrained policy leaves the
track within about 4 s (≈120 decisions). If most episodes end `stuck` instead
(`racing/stuck_rate`), check that the model was built by `train.py` (the
`--dry-run` banner shows the action bias `[0.0, 0.5, -0.5]`). A model resumed
from an older zip keeps its own weights. Also check that a reward edit hasn't
made every step net-negative, which makes parking the best policy.

**`watch` shows a car driving nonsense.**
* A red "NO VecNormalize STATS" plate or a `!!!` console warning means the
  model's `.pkl` is missing or doesn't match. Keep the statistics next to the
  model under the names in [What gets saved](#what-gets-saved-car_racingtrainingmodels).
* The model may not be the one you think: read the `[watch] chose ...` line, or
  pass `--model`.
* The physics or track differ from training. Check the `[watch] overrides:`
  line and the yellow values in PHYSICS IN EFFECT. A policy trained on the oval
  has never seen a hairpin.
* `--stochastic` samples actions. The default is deterministic.

**`[watch] ERROR: ... expects observations of shape ...` (exit 2).** The
config's `env.n_lidar` (or another observation setting) differs from the one
the model was trained with. Use the training config.

**`[warn] batch_size 4096 exceeds the rollout buffer`.** You set `--n_envs 1`,
and the trainer clamped the batch to the rollout size. This is harmless.

**`evaluate` or `watch` picked the wrong model.** Without `--model` both look
only at the run named `training.run_name` (best, then final, then newest
checkpoint). If you trained under another `--run_name`, pass the same
`--run_name` or an explicit `--model`.

**The first lap is always the slowest in `evaluate`.** Every episode there
starts on the line from a 3–15 m/s rolling start, so lap 1 includes the
acceleration. Compare best laps, or lap 2 onwards. After a random spawn
(training, `watch`) the out-lap brings the car to the line at speed, so the
first timed lap is already a flying one.

## License

MIT, see [LICENSE](LICENSE).
