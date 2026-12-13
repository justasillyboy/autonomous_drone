# Put the HailoRT Python wheel (hailort-*-linux_aarch64.whl) here before building
# docker/pi.Dockerfile. Wheels are not committed (Hailo licence, size).

The ROS Jazzy image uses Python 3.12 on ARM64. Supply the matching Python/architecture
wheel and a compatible native HailoRT library, matching the Pi PCIe driver version.
The host's installed CPython 3.13 extension is not a CPython 3.12 wheel.

With no optional wheels the build explicitly reports Hailo integration unavailable and
can still produce a CPU-only image. If wheels are supplied, pip installation and native
InferModel API import must both succeed; failures stop the build. A successful import
does not establish device access or driver compatibility: verify the exact HEF on Pi
before live HIL. See `docs/hil.md` and `docs/progress.md`.
