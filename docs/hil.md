# Hardware-in-the-loop (M5)

The planned full-HIL split puts the world and autopilot on the Mac and the real flight
stack, including Hailo perception, on the Pi 5 (target Hailo-8L per ADR-0012; the runs below used a borrowed Hailo-10H). This matches the real-flight split,
where the Pi talks MAVLink to the FC. The exact custom UAV HEF already executes on the Pi/Hailo-10H host stack with
measured NPU timing and recorded-video replay. **Stage 1 is now verified on the actual
Mac/Pi link:** the 4 November fixed-layout seed0 gate scored **200/200**, with five hits
and helipad landing in 132.94 simulated match seconds. Mission/action/MAVROS still ran on
the Mac; stage 2 and its ROS-container Python/Hailo compatibility remain open. See the
[measured record](experiments/hil/2026-11-04-pi-offload.json),
[canonical tracker](progress.md) and `edge/hailo/SETUP.md`.

A physical camera is not required for this loop: Gazebo supplies live camera frames that
respond to the simulated vehicle's motion. Recorded clips remain useful for inference
and deployment checks, while complete HIL acceptance requires commands to affect SITL and
subsequent Gazebo images. Camera troubleshooting is deferred by the owner. All actual
model training runs on Kaggle; Pi workloads here are inference and control.

```mermaid
flowchart LR
    subgraph mac[Mac: docker/sim.Dockerfile]
        gz[Gazebo] --> bridge[ros_gz_bridge] --> rep[image_transport<br/>raw -> JPEG]
        sitl[ArduCopter SITL]
        ref[sim_referee, ball_dropper,<br/>sim_operator]
    end
    subgraph pi[Pi 5: docker/pi.Dockerfile]
        mavros[MAVROS] --> mission[mission_node]
        perception[perception_node<br/>Hailo-10H] --> mission --> action[action_node] --> mavros
    end
    rep -->|/camera/image_raw/compressed<br/>Ethernet, Cyclone DDS unicast| perception
    sitl <-->|MAVLink over TCP 5760| mavros
```

## Stage 1: perception offload (no ROS on the Pi)

The 27 October [preflight](experiments/hil/2026-10-27-runtime-preflight.json) found the Pi
host's HailoRT 5.1.1 binding built only for CPython 3.13, no container engine and no ROS,
while the ROS Jazzy container is Python 3.12. Instead of changing the host stack, the first
HIL stage serves inference from the Pi's existing host environment and runs the rest of
the stack, unchanged, on the Mac:

```mermaid
flowchart LR
    subgraph mac[Mac: sim + stack, part:=all]
        gz[Gazebo] --> perception[perception_node<br/>RemoteBackend] --> mission[mission_node] --> action[action_node] --> mavros[MAVROS] --> sitl[ArduCopter SITL] --> gz
    end
    subgraph pi[Pi 5 host venv, Python 3.13]
        serve[uav-edge-serve<br/>Hailo-10H]
    end
    perception -->|frame, PNG by default| serve -->|instances + server stage times| perception
```

```bash
# Pi, in the existing host environment (no package or service changes):
uav-edge-serve --weights best.hef --host 0.0.0.0 --port 5600
# Mac: transport and NPU timing without ROS, then the full simulated mission.
uv run uav-edge-bench --weights tcp://<pi>:5600 --source frames/ --frames 300 --out remote.json
docker compose -f docker/compose.yaml run --rm --network host sim \
    ros2 launch uav_bringup sim.launch.py weights:=tcp://<pi>:5600 part:=all seed:=0
```

`weights:=tcp://host:port[?encoding=png|raw|jpeg&quality=90]` selects the remote backend;
the server's own weights and `--conf` apply. The bench's `remote_ms` separates client
encode, network, server decode, NPU inference and packing. On Mac loopback, raw and PNG
returned detections identical to local inference on 60/60 frames, while JPEG changed the
detection count on 15/60 (q90), so PNG is the default
([loopback record](experiments/hil/2026-10-31-remote-inference-loopback.json)).

On the actual Pi Wi-Fi link (4 November), PNG measured **5.31 FPS**, total p50/p95/p99
**162.695/340.356/581.685 ms**, over 300 frames after 10 warmup frames. Pi PNG decode p50
was 12.364 ms; server inference p50 was 33.014 ms. A matched-input local Pi reference
measured 31.49 FPS. Raw/PNG detection counts and labels match the local Pi reference on
60/60 lossless PNG inputs; exact detection lists match 59/60 because Mac/Pi geometry
produces a 1 px centre difference on one circle even from the same serialized mask. The
first MP4 comparison was rejected for differing decoded pixel hashes; both attempts are
retained in the [Pi record](experiments/hil/2026-11-04-pi-offload.json).

The completed mission made **3757 remote calls with zero request errors**. Client wall-call
p50/p95/p99 was **63.477/144.406/162.876 ms** on the actual 640x480 Gazebo frames; do not
substitute the recorded-video benchmark or this call timing for whole-loop wall-clock
latency. `commands.csv` measures capture-to-recorder age in **simulation time**. Pi SoC
telemetry was 45.75-50.15 C with all sampled throttling flags 0x0. Full raw/debug videos
decode; local replay is `output/hil-20261104/replay/map.mp4`. The one fixed-layout gate
does not complete the declared ten-attempt robustness batch.

Reproduction uses the isolated Pi environment `~/uav-validation/2026-11-04/venv`, the
unchanged custom HEF SHA256 `c8527cc634df6d6151203d5fd02a6355e0a8f9a06eaa7b75a63c4ccc52fb8bee`,
and Docker image `uav-sim:pi-offload-20261104`. Exact commands, wheel/image identities,
raw artifact hashes and retained runtime warnings are in the measured record. No host
packages/services or older validation overlays were changed. The server, telemetry and
simulation are stopped at the end of this batch.

This stage puts the NPU and the Pi's inference latency inside a closed loop, but mission,
action and MAVROS still run on the Mac. The separate6 November full-stack development attempt below verifies the real-flight process split, while mission scoring acceptance remains open. Report
it as "perception-offload HIL", not as full HIL.

## Stage 2: full flight stack on the Pi

The first complete full-stack Pi development mission ran on6 November: Gazebo/SITL/referee on Mac, perception/mission/action/MAVROS in an isolated ARM64 ROS Jazzy/Python3.12 rootfs on Pi, and raw local TCP to the unchanged host Python3.13/Hailo service. It made4483 inference requests with zero failures, spawned five balls and landed on the helipad; both sides exited0 and no namespace descendants remained. Referee score was **50/200**, with no scored targets. This establishes an executed process split and completed control loop, **not mission or reliability acceptance**. [Full record](experiments/hil/2026-11-06-full-stack-pi-development.json).

Local Pi inference-call p50/p95/p99 was34.049/39.566/43.082ms. Only31 raw-image/returned-command wall timestamps matched in the Mac recorder, so their distribution is a sparse, selection-biased diagnostic, not whole-mission capture-to-actuation latency. Raw/debug videos fully decode20/376 frames respectively; this is also not a complete camera recording.

[Runtime/transport preflight](experiments/hil/2026-11-06-stage2-preflight.json) retains three earlier startup/transport failures, rejected hypotheses and fixes. A controlled four-context32KiB probe reproduces one-way data with65500B Mac datagrams; changing only the Mac sender to1400B restores all8 receivers. Use `docker/cyclonedds-mac-nat.xml` for Docker Desktop, with `IFACE=eth0`, `PEER_IP=<pi>` and `ADVERTISED_IP=<mac>`. Forward matching unicast ports: domain88/indices0–32 uses29410–29475/UDP, plus SITL5760/TCP. The Pi/native-host profile remains `docker/cyclonedds.xml` with65500B. Applying1400B to both sides was a separate lossy best-effort probe, not the selected full-mission profile.

On Pi, `scripts/pi_rootfs_run.sh` runs an already-extracted image without installing host packages. Set `UAV_RUNTIME_DIR` to the directory containing `rootfs/`, `results/` and `cyclonedds.xml`, plus `PEER_IP`, `IFACE` and `ROS_DOMAIN_ID`. It maps root only inside a user namespace, supplies synthetic devices, clears inherited environment and uses `--die-with-parent`; the native lifecycle regression and completed mission verify cleanup. The host inference server stays outside the rootfs; `tcp://<pi-local-address>:5600?encoding=raw` reaches it locally without importing its CPython3.13 native binding into ROS.

The following direct-Ethernet Docker commands remain a setup template. For a rootfs run, pass the stack command through `scripts/pi_rootfs_run.sh`. Keep development and main-cohort denominators separate, and retain each result/failure before new batches.

1. A direct Ethernet cable; static addresses, e.g. Mac `10.0.0.1`, Pi `10.0.0.2`.
2. Both sides: `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`,
   `CYCLONEDDS_URI=file:///etc/cyclonedds.xml` (`docker/cyclonedds.xml`), with `IFACE` set
   to the cable's interface and `PEER_IP` to the other machine.
3. Mac:

   ```bash
   docker compose -f docker/compose.yaml run --rm --network host sim \
       ros2 launch uav_bringup sim.launch.py weights:=unused part:=sim seed:=0
   ```

4. Pi:

   ```bash
   docker run --rm --network host --device /dev/hailo0 -v /opt/uav:/models uav-pi \
       ros2 launch uav_bringup sim.launch.py weights:=/models/best.hef part:=stack \
       fcu_url:=tcp://10.0.0.1:5760 seed:=0
   ```

Both sides generate the same scenario from the seed (the Pi needs the simulated camera's
calibration).

## What it measures

- **Closed-loop latency**: capture stamp (Gazebo) to `PositionTarget` (Pi), from the
  `/perception/detections` and `/mission/command` stamps.
- **Image transport separately**: JPEG encode on the Mac, transfer, decode on the Pi. This
  cost does not exist on the real drone (the camera is local), so it is reported apart from
  perception latency.
- Success rate and failure taxonomy over N >= 10 runs (`scripts/run_monte_carlo.sh`
  adapted to start the two halves), compared with the pure-simulation Monte Carlo.

HailoRT in the container must match the PCIe driver on the host exactly; put the matching
wheel in `docker/wheels/` before building `docker/pi.Dockerfile`.

## Corrected-release development,7November

Source `de0e3a0` adds measured-motion/attitude stability and a configurable1s zero-command hold after a stationary release request. The hold covers the measured servo/telemetry delay in development;its physical bound still requires calibration. Hard forced descent retains priority. Defaults preserve the legacy core path;spatial mission mode enables stationary stability unless explicitly overridden in YAML. No ball/floor/referee parameters were tuned.

The fixed-layout full Pi process/control loop now scores200/200,with five actual spawns/five rest events and helipad landing. Randomized retest is running;this is one development success,not a robustness rate. [Complete protocol/results](experiments/hil/2026-11-07-servo-hold-development.json) retain earlier180/200 and150/200 failed attempts separately. The clean production Pi image builds/imports successfully,but native cp312 Hailo bindings remain unverified;the measured loop uses the unchanged host Python3.13 Hailo server through local raw TCP.

Timing now logs actual Pi PositionTarget publish-call returns locally and matches original camera stamps against a direct Gazebo observer. Read-only SSH/Docker clock echoes bracket the run and repeat every120wall seconds. Report sampled offset envelopes,matching denominators and negative values. Fixed development gives4316/4316header matches,estimated p50/p95/p99=81.338/249.137/541.487ms with a9.247ms sampled clock envelope. This includes instrumented processing and clock assumptions;it is not physical exposure-to-FC-actuation latency. Sparse ROS raw/debug observers do not represent complete camera coverage;direct Gazebo video is recorded separately.
