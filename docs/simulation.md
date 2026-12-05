# Closed-loop simulation

Gazebo Harmonic renders the competition field and the drone's downward camera; ArduCopter
SITL flies the drone; MAVROS connects it to the same ROS 2 nodes that run on the Pi. Only the
camera source differs: `perception_node` reads the bridged Gazebo image instead of v4l2.

```mermaid
flowchart LR
    subgraph Gazebo
        world[competition field] --> cam[downward camera]
        plugin[ArduPilot JSON plugin]
    end
    sitl[ArduCopter SITL] <--> plugin
    sitl <--> mavros[MAVROS]
    cam -->|ros_gz_bridge| perception[perception_node]
    perception --> mission[mission_node]
    mavros --> mission
    mission --> action[action_node] --> mavros
    mavros -->|servo PWM| dropper[ball_dropper] -->|spawn ball| world
    world -->|ground-truth poses| referee[sim_referee] --> json[(results/*.json)]
```

## Running it

```bash
scripts/fetch_assets.sh yolo11s-seg_synth_export-2026-04-24.onnx
docker compose -f docker/compose.yaml build sim          # 7-9 GB, builds SITL from source
SEED=7 docker compose -f docker/compose.yaml run --rm sim
docker compose -f docker/compose.yaml run --rm sim ros2 launch uav_bringup sim.launch.py \
    weights:=/assets/yolo11s-seg_synth_export-2026-04-24.onnx mode:=direction_check \
    results_dir:=/results
```

`.github/workflows/sim-smoke.yml` runs the world validation, the direction check and one
qualifier match headless on every change to the simulation or the stack.

The smoke script allocates `results/smoke-XXXXXX/` for each invocation; it cannot reuse old
results. Passing requires a valid direction check and a completed qualifier (takeoff, all
five distinct targets, five balls and a helipad landing within 300 s). Unexpected process
failures also fail the gate. Result nodes exit after writing in smoke/batch mode. Exit 124 from a launch timeout is accepted only
when a fresh valid result exists; shutdown is capped by a 30 s kill-after interval.

### Watching a run

Gazebo runs headless in the container (`gui:=true` needs a display the Mac's Docker does
not provide). Each recorded run keeps the onboard camera (`raw.mp4`), the stack's HUD
(`debug.mp4`) and a top-down replay drawn from its own records:

```bash
PYTHONPATH=ros2_ws/src/uav_sim uv run python -m uav_sim.replay results/<run>/ \
    --out output/replay-<run> [--random-layout]
```

`map.png` shows the whole match (path coloured by time, releases, hit rings, referee
events); `map.mp4` replays it at 4x. `alignment.json` checks the replay against the result:
the match start comes from the referee's takeoff rule, and every hit must follow a release
made near that target. On both 200/200 qualifier runs (seed0 `scaled-drop-20261027`, seed1
`qualifier-seed1-recorded-20261027`) all 10 hits followed a release by 1.373-1.383 s, released
0.066-0.181 m from the hit target's centre. The seed0 map also shows a 60 s detour between
F3 (55 s) and F4 (115 s): the coverage route sweeps west and back east although F4 is 2.5 m
north of F2. With `search.revisit_sightings` (31 October) the mission remembers circles it
has seen and flies to the nearest one of the target colour first: seed0 finished in 136.3 s and
seed1 in 120.6 s, both 200/200 ([record](experiments/simulation/2026-10-31-sighting-revisit.json)).
Do not load the host during runs: overload once broke the MAVROS link mid-flight.

For a seeded batch:

```bash
IMAGE=uav-sim:validation scripts/run_monte_carlo.sh 50 qualifier 0
```

Each batch gets its own `results/mc-qualifier-XXXXXX/` folder. `attempts.json` declares all
requested scenarios before the first launch and records their exit codes. Missing/invalid
results and process failures stay in the completion denominator and cause a nonzero exit.
Score statistics use only valid referee results; an unmeasured attempt is not assigned zero.

## Scenarios

`make_scenario(seed, round)` (`uav_sim/scenario.py`) fixes everything random in one seed:

| Drawn from the seed | Range |
|---|---|
| Target positions | Qualifier: figure 1 of the rulebook. Semi-final and final: uniform over the fire area, 1 m apart edge to edge and from the gates (the organisers' position matrix is not published) |
| Sun azimuth / elevation / intensity | 0-360 deg / 35-85 deg / 0.6-1.2 |
| Court floor | dark grey, slightly tinted |
| Wind (`SIM_WIND_SPD/DIR/TURB`) | 0-3 m/s, any direction, turbulence 0-0.5 |
| Sensor noise (`SIM_BARO_RND`, `SIM_GYR_RND`, `SIM_ACC_RND`) | small |

In the final, `target_mover` moves F2 back and forth along x at 0.1 m/s over +/-2.5 m.

The simulated camera is 640x480 with a 1.8 rad horizontal field of view and Brown distortion
(k1 = -0.25, k2 = 0.08); `make_world` writes the matching `sim_calibration.npz`, so the
undistortion path runs in simulation too.

The current Iris model has no range sensor connected to the ArduPilot JSON plugin's
`rng_1` input, so `RNGFND1_TYPE` is explicitly 0. Enabling the SITL rangefinder without that
input produces `Rangefinder 1: No Data` and blocks arming. The simulation uses FC altitude
with normal pre-arm checks retained. It does not yet validate ToF integration.

## The referee

`sim_referee` never reads the mission's self-reported score. It uses ground-truth poses from
Gazebo and applies the rulebook (27/02/2026) with these interpretations:

| Rule | How it is judged |
|---|---|
| Automatic takeoff (§V) | The drone first reaches 3.0 m |
| Ball in a target (§V, §VII-2) | The ball comes to rest inside the target's circle; each target scores once; a second ball in a done target scores nothing |
| Altitude below 3.0 m (§VII-1) | 5 points per full 5 s below 3.0 m, from the first time the drone reaches 3.0 m until it is above the helipad area (+1 m) for landing |
| Leaving the field (§VII-1) | 5 points per full 5 s outside the 24 x 12 m rectangle |
| Touching a TZ gate (§VII-1) | 5 points per contact episode, judged geometrically (drone sphere of 0.3 m against the ring and post) |
| Automatic landing (§VI) | Touchdown with the whole drone inside the 1.5 m helipad |
| Match time | 300 s from arming; a touchdown ends the match |

Each run writes `results/<round>-<seed>.json` with the score breakdown, every event and a
failure taxonomy (`no_takeoff`, `targets_missed`, `missed_drop`, `altitude_penalty`,
`out_of_bounds`, `gate_contact`, `timeout`, `landed_outside_helipad`).

## What the simulation found before it ran

Writing the bridge for SITL exposed two integration gaps that would also have hit the real
drone: ArduCopter ignores GUIDED velocity setpoints while landed (`action_node` now sends
`MAV_CMD_NAV_TAKEOFF` once), and a GUIDED velocity descent sits on the pad with motors
running (`action_node` switches to LAND once the mission says LAND over the helipad).

## Local integration status (25 October 2026)

The isolated direction check passed (descend 0.793 m, right 0.736 m, clockwise 58.148 deg).
The first qualifier diagnostic took off and detected the helipad but skipped all fires:
its yaw-only search remains over the start pad with the first fire 8.75 m away. Spatial
search/navigation and a fresh five-drop qualifier remain required. Do not run the 50-seed
acceptance batch until this systematic navigation gap is resolved.

Ground truth uses per-model PosePublisher headers: the Jazzy TF bridge does not read
SceneBroadcaster Pose.name. Smoke/batch containers use `--network none` (internal ROS
communication still works), while ROS tests default to domain 91. Simulated ONNX uses
two intra-op threads without busy spinning. `MATCH_TIMEOUT_S` defaults to 3600 wall
seconds to accommodate slow software rendering; the match deadline stays 300 simulated
seconds.

Touchdown is judged from the model origin at 0.215 m or lower, accounting for Iris
landing legs (0.195 m below origin), the 0.01 m pad and 0.01 m contact tolerance. The
previous 0.15 m threshold was physically unreachable for an upright landed Iris.
